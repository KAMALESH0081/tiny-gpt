# Decision log

Short ADR-style entries: context, decision, why. Newest at the bottom. Status is
**Accepted**, **Proposed** (waiting for Kamal's OK), or **Superseded by D-xxx**.

---

### D-001: Package name and `src/` layout (Accepted, 2026-12-21)
- **Decision:** package `tinygpt` under `src/`, installed in editable mode (`pip install -e .`).
- **Why:** the `src/` layout forces tests to run against the installed package (catches
  missing-file/packaging bugs) and is the convention in mature Python projects.

### D-002: Config system: dataclasses + YAML, no Hydra/OmegaConf (Accepted, 2026-12-21)
- **Decision:** ~200-line own loader: typed dataclasses, `extends:` inheritance, dotted CLI overrides, strict unknown-key errors.
- **Why:** fits the from-scratch spirit, zero heavy dependencies, and strict keys catch the classic
  "typo silently ignored, ablation invalid" bug. Fields are added only when the code that uses them lands.

### D-003: Plan restructured as "correct → fast → clever" (Accepted, 2026-12-21)
- **Changes from the original plan:**
  - Added a dedicated **performance phase** (profiling, compile, DDP on 2×T4, chunked CE, foreach optimizers, MFU).
  - Added **bits-per-byte** as the main metric, so tokenizer-size ablations are comparable.
  - Added **near-dedup (MinHash)**, CI, Kaggle launcher, bit-exact resume.
  - Moved KV cache + sampling into the baseline phase (MLA's whole point is KV-cache size, so it must exist first).
  - **Removed** full PPO RLHF (GRPO teaches the RL lesson at a fraction of the cost).
  - **Parked** as stretch goals: block recursion, YaRN, speculative decoding.
- **Why:** optimizations are only trustworthy when measured against a correct, tested baseline.

### D-004: Hardware reality (Accepted, 2026-12-21)
- GTX 1060 (sm_61): fp16 autocast + loss scaling, **eager mode only** (Triton needs sm ≥ 7.0),
  and needs a PyTorch wheel that still ships sm_61 kernels (see SETUP.md).
- T4 (sm_75): fp16 tensor cores, no native bf16 → fp16 + loss scaling; `torch.compile` OK; 2 GPUs → DDP.
- QK-Norm and z-loss are kept partly *because* they make fp16 training stable.

### D-005: Clarifications to the from-scratch rules (Accepted by Kamal, 2026-12-22)
1. `torch.distributed` (DDP, all-reduce) is allowed. It is PyTorch-level, like autocast.
2. `torch.amp.GradScaler` is allowed at first; writing our own scaler is a stretch goal.
3. Downloading raw datasets with `huggingface_hub`/`datasets` is allowed **only for fetching
   files**; all processing (cleaning, dedup, tokenizing) is our own code.
4. `torch.profiler` and TensorBoard's `SummaryWriter` are allowed (tooling, not model logic).

### D-006: Tokenizer design (Accepted, 2026-12-22)
- **Decision:** byte-level BPE; GPT-4-style regex pre-tokenizer rewritten for stdlib `re`
  (letters `[^\W\d_]`, digits in groups of 3); 9 special tokens placed *after* the merges;
  `vocab_size = 16384` (multiple of 64) so `merges = vocab_size - 256 - 9`.
- **Why:** byte-level has no `<unk>`; stdlib `re` avoids adding the third-party `regex` package;
  specials after merges keep the merge ids contiguous and let the special set grow later without
  renumbering merges; a multiple of 64 keeps embedding/LM-head matmuls GPU-friendly.
- **Speed:** train on unique chunks with frequencies, incremental pair counts via an inverted
  index and a lazy heap; encode with merge ranks + chunk cache. Verified equal to a naive
  textbook BPE and to sequential-merge-order encoding in tests.
- **Known limit:** `[^\W\d_]` treats a few non-Latin marks differently from Unicode `\p{L}`; it is
  lossless either way (tested), only the chunk boundaries differ slightly.

### D-007: Data pipeline design (Accepted, 2026-12-22)
- **Storage:** flat `uint16` shards + `meta.json` (vocab size, tokenizer fingerprint, counts). 2 bytes/token;
  memory-mapped, so RAM use is near zero. Requires vocab < 65,536 (checked).
- **Documents:** `<|eos|>` appended to each; sequences are packed back to back (no padding waste).
  Document-aware attention masking is an optional Phase 5 item.
- **Split:** by content hash (`val_permille`, default 0.5%), so it is deterministic, needs no shuffle
  and cannot leak the same text into both sets.
- **Loader:** a batch is a pure function of `(seed, step)` (`default_rng([seed, step])`), so resuming
  needs no loader state. Background thread + pinned memory + `non_blocking` copy hides the I/O.
- **Cleaning:** NFC normalization, control-char removal, length / alpha-ratio / repeated-line filters,
  exact dedup (blake2b-64). Near-dedup (MinHash + LSH, 128 perms, 16 bands × 8 rows, threshold ≈ 0.71)
  is optional (`--near-dedup`) because it costs ~0.5 ms/doc and ~1 KB RAM/doc. Use it on web data
  (Phase 8), not on synthetic TinyStories.
- **Pitfall found:** `urllib` downloads can stall silently on large files → the fetch script uses socket
  timeouts, retries and HTTP Range resume.

### D-008: Baseline model design (Accepted, 2026-12-22)
- **Layout:** pre-RMSNorm blocks, RoPE (half-split layout), SwiGLU with hidden size ~8/3·d rounded to 64,
  GQA (6 query / 2 KV heads at the default size), QK-Norm before RoPE, no biases, tied embeddings.
- **Two attention paths:** a hand-written reference (`attend_manual`, softmax in fp32) and
  `F.scaled_dot_product_attention` (`attn_impl: sdpa`, the default). Tests assert they agree.
- **KV cache:** pre-allocated tensor `(layer, batch, kv_head, max_len, head_dim)`; stores post-RoPE keys;
  `cache.length` is the single source of truth for the position of the next token.
- **Init:** N(0, 0.02) everywhere; residual output projections (`attn.wo`, `mlp.w_down`) use
  0.02/sqrt(2·n_layer) (GPT-2). Norm gains start at 1.
- **Loss in fp32:** logits are cast to float before cross-entropy (fp16 logsumexp is unsafe).
- **Test pitfall:** with tied embeddings, targets equal to inputs score *below* ln(V) at init because the
  output layer favours "repeat the input token". Initial-loss tests must use independent targets.
- **Deferred:** logit z-loss and chunked cross-entropy (Phases 4-5), MLA / MoE / MTP (Phase 7).

### D-009: Training engine design (Accepted, 2026-12-22)
- **AdamW** is our own (reference loop); `torch.optim.AdamW` is used only as a test oracle (agreement ~1e-6).
  beta2 = 0.95, decoupled weight decay on matrices only. Optimizer state is cloned on load (a first
  version aliased tensors between optimizers, caught by a test).
- **Loss scaling is our own** (`LossScaler`, rather than `torch.amp.GradScaler`): D-005.2 allows the
  built-in, but it was ~60 lines and removes duck-typing risk with a custom optimizer. It fuses unscale +
  global-norm clip, skips the step on inf/nan, halves the scale on overflow and doubles it after
  `growth_interval` good steps. Disabled (scale 1) for fp32/bf16.
- **Schedules** are pure functions of step (`lr_at`): warmup+cosine and WSD (linear decay over the last
  `decay_frac`). WSD's plateau does not depend on `max_steps`, which is why it suits resumable runs.
- **Resume** is exact: atomic checkpoint writes (tmp + `os.replace`), a `last_prev.pt` fallback, and a
  loader that restarts at `step * grad_accum_steps` because batches are a function of (seed, index).
  A test checks 20 straight steps == 10 + resume + 10, bit for bit (needs a step-independent schedule).
- **Time budget:** `train.max_minutes` stops gracefully with a checkpoint so a free session never loses work.
- **z-loss** (`model.z_loss`, PaLM) is applied in training mode only; eval always reports pure cross-entropy.
- **Metric:** val bits-per-byte = val_loss / ln 2 / bytes_per_token (from the shard metadata, which counts
  the appended <|eos|> tokens, so it is very slightly optimistic; consistent across our runs).
- **Not yet verified on real hardware:** fp16 autocast + loss scaling on a GPU. The Kaggle smoke run does that.
- **Kaggle packaging:** two private datasets (code+tokenizer, shards) + a script kernel with internet off;
  the code is put on `sys.path` instead of pip-installed, so no network is needed.

### D-010: Kaggle smoke-test findings (Accepted, 2026-12-22)
- fp16 autocast + our loss scaler trained the 18.9M model on a T4 with **0 skipped steps** and a healthy
  loss curve, so the fp16 path and QK-Norm are fine on Turing hardware. Not yet checked: Pascal (GTX 1060).
- Throughput rose from 4.4k to 29.5k tokens/s over the run. Cause (likely): cold reads of memory-mapped shards
  from the read-only input mount. Mitigation in the launcher: copy shards to /tmp first. Re-measure next run.
- Only 1 of the 2 T4s is used (DDP is Phase 5). 29.5k tok/s x ~113 MFLOPs/token is ~3.3 TFLOPS, about 5% of the
  T4's 65 TFLOPS fp16 peak, so there is a lot of headroom for the Phase 5 performance work.
- Datasets mount at `/kaggle/input/datasets/<owner>/<slug>` (not `/kaggle/input/<slug>`), so the launcher
  searches recursively. Kernel API token is a new-style `KGAT_` token stored in `~/.kaggle/access_token`.
- **Resume across sessions verified (2026-12-22):** attaching the previous kernel as `kernel_sources` mounts its
  output under `/kaggle/input`; the launcher copied `runs/smoke` to `/kaggle/working`, the trainer logged
  "resumed ... at step 197" and finished step 400 with 0 skipped steps. Copying shards to /tmp fixed the cold-read
  slowness: a steady 46.6k tok/s (about 1.6x the earlier 29.5k) on one T4, roughly 8% of fp16 peak.
- **Correction (Phase 5):** the "~5% / ~8% of peak" figures above used 113 MFLOPs/token (weights only) and
  left out the attention term. With the PaLM formula (151 MFLOPs/token) the same 46.6k tok/s is **~11% MFU**.
- Kaggle resume recipe: keep `kernel_sources` pointing at this kernel's own id; each push resumes from the last
  completed version's output. Keep `max_steps` and the schedule unchanged between sessions.

### D-011: Phase 5 starts from a profile, and the profile reorders the plan (Accepted, 2026-12-22)
**Context.** The baseline trains at 47k tok/s (11% MFU) on one T4. The roadmap listed seven optimizations; before
building any, `scripts/bench.py` timed each phase of the step and ran `torch.profiler` on a real T4.

**Findings (docs/EXPERIMENTS.md, "Benchmarks (Phase 5)").**
- The optimizer and gradient clipping are **under 1%** of the step. A foreach/fused AdamW cannot give more than
  ~1%, so it is dropped from the critical path (kept only as a cheap cleanup if time allows).
- The GPU is the bottleneck (CPU waits on a full launch queue), so hiding launch overhead (CUDA graphs) won't help.
  Less GPU work will.
- Matmuls are only ~20% of GPU time. The rest is memory-bound elementwise work: RMSNorm/RoPE/SwiGLU multiplies,
  fp32<->fp16 casts, and the softmax over the (tokens x 16,384) logits. This is exactly what kernel fusion removes.
- `torch.compile` gives **1.77x** (83k tok/s, 19.4% MFU) and halves memory (7.0 -> 3.7 GB) by fusing those ops.
- SDPA is 2x faster and uses 40% less memory than our manual attention (the manual one stays as the test oracle).
- Peak memory at micro-batch 16 is 7 GB for an 18.9M-parameter model, dominated by the logits for the loss.
  A micro-batch of 32 does not fit eagerly.

**Decision: order of work.**
1. `torch.compile` on T4 (done by flag; verify numerically against eager, and measure compile time).
2. Data parallel on 2 x T4 with our own gradient all-reduce, world-size invariant (same global batch, same trajectory).
3. Chunked cross-entropy (memory, and the only path for the GTX 1060, which cannot compile).
4. Activation checkpointing flag, shape hygiene checks; fused optimizer only as a cleanup.
**Why:** each step is ordered by measured gain per unit of risk, and every step gets a test and a benchmark row.

### D-012: Data parallelism with our own gradient all-reduce (Accepted, 2026-12-22)
**Context.** Kaggle gives 2 x T4. The model is tiny (76 MB of fp32 gradients), so communication is cheap and the
design question is correctness: the run must be reproducible and resumable no matter how many GPUs a session has.

**Decision.**
- Launch with `torch.distributed.run` (torchrun); `tinygpt.utils.dist` reads `RANK/WORLD_SIZE/LOCAL_RANK`. Without
  torchrun everything is a no-op, so single-GPU and CPU runs are unchanged (the existing bit-exact resume test passes).
- **`train.grad_accum_steps` means micro-batches per optimizer step across all GPUs.** With W GPUs each runs
  `grad_accum_steps / W` of them (must divide evenly) and divides each loss by the global count. The **sum** of the
  per-GPU gradients is then exactly the single-GPU gradient, and tokens/step does not change with W.
- Rank r reads global batches r, r+W, r+2W, ... (`PrefetchLoader(stride=W)`). Together the ranks see the same
  batches a single process would, so **a checkpoint resumes on any number of GPUs**.
- One `all_reduce` per optimizer step over one flat gradient buffer, run **before** unscale/clip. Every rank then
  computes the same norm and the same skip-or-step decision, and their loss scales stay equal with no extra sync.
- Own all-reduce instead of `DistributedDataParallel`: ~15 lines, no hooks, and it makes accumulation and loss
  scaling visible. Cost: no overlap of communication with backward. The benchmark reports the all-reduce share of
  the step; if it is large, bucketed overlap becomes the next optimization.
- Rank 0 alone logs and writes checkpoints; every rank evaluates (identical results, runs in parallel, no collective).
  The `max_minutes` stop is agreed by an all-reduce(MAX) so no rank is left waiting in a collective.
- Loss logging no longer syncs the host every micro-batch: the running loss stays on the GPU until a log step.

**Verification (CPU, gloo, `tests/test_distributed.py`).** 2 processes match 1 process after 12 steps (max weight
difference < 1e-4); resuming a 2-process checkpoint on 1 process matches the straight single-process run; a
deliberately wrong data split fails the test (weights differ by 0.04). NCCL on 2 x T4 is measured in EXPERIMENTS.md.

### D-013: Phase 5 outcome: what is on by default and what is not (Accepted, 2026-12-22)
**Measured on Kaggle T4s (docs/EXPERIMENTS.md, four sessions).**
| Idea | Result | Decision |
|---|---|---|
| `torch.compile` | 1.66-1.87x (mean 1.76x), memory 7.0 -> 3.7 GB, fp16 gradients match eager (cosine 0.999999) | **on** for T4 (`configs/kaggle_t4x2.yaml`); off on the GTX 1060 (Triton needs sm_70+) |
| Data parallel, own all-reduce | 1.84-1.91x on 2 GPUs, all-reduce 4.6% of the step, same loss curve on real data | **on** with 2 GPUs (automatic under torchrun) |
| Micro-batch | 16 best; 8 is -4%, 32 is -5% | keep 16 x accum 4 |
| `optim.foreach` | +0.1% to +2.5%, inside the noise: AdamW is memory-bandwidth-bound (~23 passes over 76 MB) | **off**; kept, tested |
| `model.ce_chunk_tokens` | -1.0 GB (compiled) / -2.7 GB (eager), costs 4-13% speed | **off**; for bigger vocabularies, models or the 6 GB GTX 1060 |
| `model.checkpoint_blocks` | -2.9 GB, -23% speed | **off**; for bigger models |
| `compile_mode=max-autotune-no-cudagraphs` | no gain, first step 161 s | not used (T4 has too few SMs for GEMM autotune) |
| `compile_mode=reduce-overhead` (CUDA graphs) | crashes with gradient accumulation; and the GPU is the bottleneck, not launches | not used |

**What is left (not done on purpose).** (1) Overlapping the all-reduce with the last backward pass could recover at most
4.6%; it needs bucketing hooks like DDP and is not worth the complexity at this size. (2) Attention is 30% of the compiled
step; a T4 has no FlashAttention, and a custom kernel is out of scope. (3) Document-aware attention masking (optional in
the roadmap) is skipped: TinyStories documents are short and separated by `<|eos|>`, and the first run reached 0.486 bpb
without it; revisit in Phase 8 if packed-document leakage matters. (4) The GTX 1060 has not been measured; the command
is in docs/SETUP.md.

**Method lessons.** Compare only rows from the same Kaggle session (the same code varied by ~10% between sessions); put the
risky variants last; warm up before timing (the first compiled step costs 25-35 s); synchronise around phases;
synthetic tokens are fine for step cost; always check optimized paths against the plain path (tests on CPU, parity tests on the GPU).


### D-014: Muon, and how it is combined with AdamW (Accepted, 2026-12-22)
**Context.** Phase 6 compares optimizers. Muon (Jordan et al. 2024) replaces the momentum matrix of a 2-D weight by its
orthogonal polar factor, computed with a few Newton-Schulz matrix-multiply iterations. We write it ourselves
(`src/tinygpt/optim/muon.py`); `torch.optim.Muon` exists in recent PyTorch and is used only as a test oracle.

**Decisions.**
- **Muon for the hidden 2-D matrices of the transformer blocks (attention q/k/v/o, MLP); AdamW for the token
  embedding (which is also the tied head), the untied head and every norm gain.** Muon's premise is that the weight is a
  linear map between activations; an embedding is a lookup table and a gain is a vector. This is the split of the
  reference implementations (modded-nanogpt, Moonlight). `partition_params` is tested for tied and untied models.
- **Two learning rates, one schedule.** `optim.lr` is the AdamW groups' peak and `optim.muon_lr` the Muon group's; the
  warmup/WSD/cosine *shape* is shared and each group keeps its own peak. Weight decay is decoupled for both (the
  update is `p *= 1 - lr * wd` before the step), 0.1 on matrices and the embedding, 0 on 1-D parameters.
- **Update scale is a flag.** `spectral` (sqrt(max(1, rows/cols)), Yang-Simon-Bernstein 2023) is the one that should
  let the best learning rate transfer across widths; `rms` (0.2 * sqrt(max(rows, cols)), Moonlight) matches AdamW's update
  size so AdamW's learning rate can be reused. Both stay so the width-transfer sweep can say which is better. Default
  `spectral`.
- **Newton-Schulz in a configurable dtype** (`muon_ns_dtype`, default fp32 for the laptop). The input is normalised
  by its Frobenius norm first, so fp16 is safe: measured cosine to the fp32 result 0.999994 (bf16: 0.99965). On a T4,
  which has no bf16 tensor cores, fp16 is the right choice; the GPU tests check it.
- **A `foreach` fast path** (`optim.foreach=true`): one multi-tensor momentum update, and the Newton-Schulz iteration run
  once per *shape* on a stacked batch instead of once per matrix. It matters because the proxy model's matrices are tiny and
  the step is launch-bound; it is tested to equal the plain loop.
- **State and resume.** A shared `GroupedOptimizer` base owns param groups, per-parameter state and a position-keyed
  `state_dict` (the same format AdamW already used). `HybridOptimizer` stores `{"muon": ..., "adamw": ...}`; resuming is bit-exact
  (tested), and loading a plain-AdamW checkpoint into a Muon run raises a clear error instead of silently restarting
  the optimizer state.
- **Not done:** attention-logit soft-capping (QK-Norm already bounds the logits), a muP implementation (we measure the
  learning-rate-vs-width law instead), Muon on the embedding, distributed Muon (each rank holds the full model).

**Verification.** 27 tests, including a comparison with `torch.optim.Muon` for both scale modes, the singular-value band
of the quintic iteration, exact convergence of the cubic one to the SVD polar factor, and five deliberately broken
variants (no shape scale, no Nesterov, no weight decay, foreach without the scale, no normalisation) that the suite catches.

### D-015: The recipe flags and the experiment machine (Accepted, 2026-12-22)
**New flags (every behaviour is a config field, all off by default so Phase 5 runs are unchanged).**
`optim.decay_shape` (linear / sqrt / cosine WSD decay), `model.logit_softcap` (cap * tanh(logits / cap), final logits only),
`model.mlp=relu2` (Primer; hidden 4d has the same parameter count as SwiGLU at 8d/3), `model.head_zero_init` (untied
head, muP "zero readout": logits and gradients start at exactly 0 so the loss starts at ln V), `train.snapshot_steps` (keep
`snap_<step>.pt` for WSD branching), `train.eval_steps: 0` (the whole validation set). z-loss already existed.

**Sweeps are files.** One YAML per experiment in `configs/sweeps/` (`src/tinygpt/sweep/spec.py`): a base config, common
overrides, a token budget, and a grid of axes. Every run is its own `scripts/train.py` process pinned to one GPU
(`CUDA_VISIBLE_DEVICES`), two at a time on the 2 x T4: a crash or a diverged run cannot take the sweep down; each run
starts from a clean CUDA state; and for a 4-19M model two *different* runs in parallel are much more efficient than
data-parallel training of one (the all-reduce is 5% of a 19M step and is pure overhead at 4M). Each run writes a
`result.json` (final and best bpb, tokens/s, skipped fp16 steps, diverged flag, val curve); a finished run is skipped when
the sweep is started again, and a finished run whose saved config differs from the spec is *stale* and refused (so old and
new results never mix). `--prune` deletes `last.pt` of finished runs (a Kaggle output has to be downloaded; snapshots stay).

**Methodology (the part that decides whether a table can be trusted).**
1. **Noise floor before any comparison:** the same config with several seeds; a difference counts only if it clearly
   exceeds the spread (about 2 sigma). Reports show mean +- std (n) per cell.
2. **One token budget per comparison, and bits-per-byte as the metric**, so widths and tokenizers are comparable.
   Budgets are also expressible in bytes of text (`text_bytes`) for the tokenizer ablation.
3. **Every variant gets its own tuned learning rate** (a variant that wins only because it sits closer to its optimum is
   not a finding). The optimum is read between grid points with a parabola in log2(lr) and flagged when it sits at the
   edge of the grid (`scripts/sweep_report.py --optimum optim.lr --by model.d_model`).
4. **Equal-token and equal-time columns.** Equal time re-runs the more expensive variant with fewer tokens, because a
   schedule must see its own end.
5. **The recipe is tuned on TinyStories-only proxies** and has to be re-checked in Phase 8 (the data mix changes what is
   best); the confirmation runs on the 19M model say how well a 3.7M proxy predicts the real one.

### D-016: Phase 6 outcome: the recipe, and what is not adopted (Accepted, 2026-12-23)
**Measured on Kaggle 2 x T4 (docs/EXPERIMENTS.md, stages A-D: 114 runs in 392 kernel minutes = 6.54 h of the 7 h Kamal approved).**
Noise floor first: sigma = 0.003 bpb per run at width 128; a difference counts beyond 2 standard errors.

| Idea | Result | Decision |
|---|---|---|
| Muon (hidden matrices) + AdamW (embedding, norms) against AdamW | proxy, 50M tokens: 0.6552 vs 0.6820 (-0.027, 13 std. errors); 19M model, 100M tokens: 0.5352 vs 0.5513 (-0.016, 4.4 std. errors, numbers below) | **adopt** |
| Muon learning rate | best 0.0082 / 0.0075 / 0.0064 at width 128 / 256 / 384 (fitted exponent -0.23; AdamW -1.55, a 5x fall); the width-128 rate costs +0.0011 bpb at width 384 | **`optim.muon_lr=0.007` at every width**; tune it once on the proxy, not per size |
| Update scale | `rms` reaches the same loss at its own best rate, but that rate fell from at most 0.004 (width 128) to at most 0.002 (width 256; both at the edge of the grid), because the rule contains sqrt(width) | **`spectral`** (the default) |
| Newton-Schulz precision | fp16 = fp32 in loss (0.5752 vs 0.5759); Muon runs at 0.97x of AdamW's speed at width 384 with fp16 (fp32: 0.83x cross-kernel) | **`muon_ns_dtype=fp16`** on the T4; `foreach=true` |
| Schedule | WSD matches cosine (within 0.005 at 50M and 100M tokens, 0.005-0.010 better at 25M); one stable run plus decay branches costs 115M tokens for three budgets against 175M for three cosine runs. Decay 10% is worse (+2.1 std. errors), 40% better than 20% (-1.7); sqrt shape -0.003 (one seed) | **WSD, `decay_frac` 0.2 or more** (0.3-0.4 for short runs); `linear` stays the default, `sqrt` is a free ablation on the Phase 8 branches |
| Batch size | at 50M tokens the loss degrades above 32k tokens per step (64k +0.009, 128k +0.034, 256k +0.114); the best Muon rate grows only as batch^0.33 | the proxy keeps **32,768 tokens/step**; the critical batch size grows with the budget, so Phase 8 picks its batch with a short test on its own mix (the base run used 65,536) |
| Logit soft-cap, z-loss, ReLU^2, untied head, zero-init untied head | every one within 1.2 standard errors of the reference (3 seeds each); the soft-cap costs 15% speed | **none adopted** (flags stay, off); SwiGLU and tied embeddings stay |
| Tokenizer size 8k / 16k / 32k | tie in bits-per-byte at equal text (0.6466 / 0.6464 / 0.6451; the std. error of a difference is 0.0042); 32k is 19% slower than 16k, 8k 31% faster | **keep the 16k tokenizer** for TinyStories; repeat the comparison on a sample of the Phase 8 mix before training that tokenizer |

The first row's 19M numbers, exactly: Muon (two seeds) **0.5352 and 0.5352**, AdamW **0.5513** at 100M tokens (-0.0161, -2.9%, 4.4 standard errors);
at equal wall-clock AdamW is 0.0102 worse with 11% more tokens (and 8% more time), and 0.0145 worse when interpolated to Muon's
time. Muon is a token-efficiency gain of about 1.5x at 50M tokens and 1.3x at 100M for a 3% slower step.

**The recipe, as flags** (width 384, Kaggle T4): `optim.name=muon optim.foreach=true optim.muon_scale=spectral
optim.muon_lr=0.007 optim.muon_ns_dtype=fp16 optim.lr=2e-3 optim.schedule=wsd optim.decay_frac=0.2`, weight decay 0.1,
warmup 3M tokens (92 steps of 32,768). `optim.lr` (the AdamW rate for the embedding and the norm gains) is still set per
width (8e-3 at width 128, 2e-3 at 256 and 384); it matters little (at most 0.004 bpb).

**Why adopt Muon although its margin shrinks with the budget.** It costs 3% of the step. Even a token-efficiency factor of 1.1x
would pay for that, and the measured factor fell from 1.5x to 1.3x between 50M and 100M tokens, not to 1.0x. What happens at
Phase 8's 0.5-1B tokens is not measured; the base run's AdamW curve (0.486 bpb at 380M tokens) is the comparison to beat.

**What is not settled (said plainly).**
1. **TinyStories only.** The proxy and the 19M confirmation both train on TinyStories; FineWeb-Edu text can move the best
   learning rate, the best batch and the best vocabulary size. Re-check `muon_lr`, the batch and the vocabulary with short runs at the
   start of Phase 8.
2. **Neither optimizer was re-tuned for 100M tokens.** AdamW's 2e-3 and Muon's 0.007 come from 50M-token sweeps.
3. **Small samples.** The two Muon seeds at width 384 cannot estimate the noise there; the schedule-shape ordering (sqrt <=
   linear <= cosine) is one seed; the best rates at batch 128k and 256k were at the edge of the grid (not bracketed, but
   extrapolating the curve cannot close a 0.03-0.11 gap).
4. **The GTX 1060 has not been measured** (command in docs/SETUP.md); fp16 Newton-Schulz was validated on the T4 only.

**Method lessons.** (1) The noise floor paid for itself: at equal tokens only 5 of the 17 variants of the proxy table differ
from the reference by more than 2 standard errors, and none of the five small-model tricks does (the soft-cap loses at equal
time only, because it is 15% slower). (2) Compare speeds only within one kernel and on the same GPU: the cross-kernel Muon/AdamW ratio of
stage C (0.90x) was 7 points away from the same-kernel one (0.97x), and GPU 1 of the Kaggle pair ran 10% slower than GPU 0, so
the stage D design runs every optimizer once on each GPU. (3) Plan an equal-time run from a measured speed, not a predicted
one: `adamw-t111` was sized for a 0.90x Muon and so trained 8% longer than Muon (the comparison stayed conservative, but its
tokens were wasted). (4) A grid has to bracket the optimum: in stage B the best Muon rate sat on the lowest grid point at
widths 256 and 384, which cost a second stage to extend (`sweep_report.py --optimum` flags an optimum on the edge).

### D-017: Phase 7: one architecture variant, a mixture of experts, and three left out (Accepted, 2026-12-23)
**Context.** Phase 7 was four variants (MLA, DeepSeekMoE, MTP, sliding-window attention) and an ablation table. Kamal cut it ("we
are doing testing so much time than the actual training itself") and approved this plan: build the MoE on the laptop with a few
seconds-long tests, run one Kaggle pilot of under an hour against the dense model, then start the main run. MLA, MTP and
sliding-window attention get a study note (docs/learning/07-*.md) and no code. The pilot, not an ablation table, decides whether
the main run is a MoE (the rule was fixed before it ran, see the end of this entry).

**The layer** (`src/tinygpt/model/moe.py`, flag `model.mlp=moe`, fields `moe_*` in `ModelConfig`).
- **Layout, DeepSeekMoE (Dai et al. 2024):** one always-on shared expert (hidden width 256) and 16 fine-grained routed experts
  (hidden width 128), the top 6 per token, every expert a SwiGLU. The active hidden width is 256 + 6 x 128 = 1,024, the dense
  layer's `ffn_dim`, so the active parameters and the FLOPs per token match the dense model (18.93M against 18.88M; the
  difference is the router) while the total is **30.73M**. Fine-grained experts give a token many more combinations (C(16,6) =
  8,008 against 16 choices for one expert out of 16), and the shared expert holds what every token needs, so the routed experts
  need not each learn it again. Whether that pays at 19M parameters is exactly what the pilot measures.
- **Router, DeepSeek-V3:** sigmoid scores, computed in fp32 with autocast off (a hard top-k decision on fp16 scores would tie often
  and make eager and compiled runs disagree). The top-k is chosen on `score + bias`; the gate weights are the *unbiased* scores of
  the chosen experts divided by their sum, so balancing steers *which* experts run, never *how much* they count. No routed scale
  factor (1.0).
- **Load balancing without a loss (Wang et al. 2024, DeepSeek-V3):** `bias` is a buffer, not a parameter (a checkpoint keeps it,
  the optimizer never sees it). After each optimizer step, per layer, `bias += 0.001 * sign(mean_load - load)`: an expert that
  got more than its share becomes less attractive, an idle one more. The counts are summed over the GPUs (one tiny all-reduce
  per step) so every rank applies the same bias. There is no balance term in the loss, so nothing pulls against the language
  gradient. Test: an imposed imbalance (bias 0.3 on one expert, step 0.005) falls from the busiest expert at 2.59x its fair share
  to 1.05x in 100 steps.
- **Static shapes through a capacity (GShard / Switch Transformer):** each expert processes exactly `ceil(1.25 x tokens x 6 / 16)`
  slots in training. The tokens are scattered into an `(experts, slots, d)` buffer, the three SwiGLU matrices run as three
  `torch.bmm`s, and the results are gathered back, so `torch.compile` sees fixed shapes and there is no sort, no `bincount` and
  no data-dependent size. An expert asked for more than its capacity drops its *latest* arrivals: their output from that expert
  is 0 and they keep the residual stream, the shared expert and their other experts. Causality: whether a token is dropped
  depends only on tokens *before* it in the flattened batch, never on later ones.
- **Evaluation, `no_grad` and cached decoding never drop** (capacity = the number of tokens). Otherwise a one-token decode step
  would never drop while the full forward could, and the KV-cache test (cached decoding equals the full forward) would fail.
  Training logs `moe_max_load` (busiest expert / fair share) and `moe_drop` (share of assignments dropped) every logging interval.
- **Optimizers:** every expert and the shared expert is an ordinary 2-D `Linear`, so Muon takes each matrix as it is (each expert
  orthogonalized on its own, equal-shaped ones stacked by the `foreach` path). The 16 x 384 router goes to AdamW with the
  embedding and the norm gains (`ADAM_ONLY_SUFFIXES`): it is a classifier, not a hidden map. This choice was not ablated.
- The residual-scaled initialization rule now matches any weight called `w_down` (the dense model's init is bit-identical).

**Not done, and why.** The router z-loss of ST-MoE (the sigmoid scores are bounded in (0, 1), so there is no logit blow-up to
penalize, and a loss term would need an auxiliary-loss path through `torch.compile`); DeepSeek-V3's sequence-wise balance loss
(the bias alone is the whole mechanism here); a dense first layer; tuning the capacity factor, the bias step or a routed scale;
expert parallelism (every GPU holds all experts). **MLA, MTP and sliding-window attention are not built:** the KV cache is
already 4.0 KiB per token with two KV heads and an MLA cache at DeepSeek's proportions (a 256-wide latent plus a 32-wide RoPE key
per layer) would be 4.5 KiB; a multi-token head adds 43% to the matmul work because the 16k-vocabulary head is a third of it
and models this small usually lose; and a window over a 1,024-token context has nothing to save. Numbers in docs/learning/07-*.md.

**Verification.** `tests/test_moe.py` (8 tests, 3 s on the CPU): the batched layer equals a token-by-token reference with and
without capacity drops, including the load and drop counters; evaluation never drops even when every token picks the same
experts; the bias undoes an imposed imbalance; gradients reach the router, the experts and the shared expert while the bias is
not a parameter; parameter counts, active counts and the `ffn_dim` label; cached decoding equals the full forward; the router
is on AdamW and the experts on Muon; a short training run logs the MoE columns, balances and resumes bit for bit. Two GPU tests
on a T4 (`tests/test_gpu.py -k moe`): fp16 and `torch.compile` match the fp32 eager gradient to cosine 0.99999, and Muon with fp16
Newton-Schulz and compile fits a batch (loss 9.78 -> 2.95 in 15 steps). The full suite now passes 216 tests on the laptop (8 GPU tests skip there).

**What it costs (measured, docs/EXPERIMENTS.md, Phase 7).** 1.55x per token (57.9k against 90.0k tokens/s on one T4, 13.5% against
20.9% MFU, 5.2 against 3.7 GB), because the dispatch is memory-bound gathers and scatters and each expert's matmul is only
384 x 128. At the Phase 6 equal-time slope that is worth 0.023 bpb, so a MoE must be better than about 0.03 bpb to pay for itself.

**The rule for the pilot, fixed before it ran.** Two MoE runs (seeds 1337 and 1338) at 100M tokens, on the recipe and the
schedule of the two dense stage-D2 runs (val bpb 0.5352 and 0.5352). The main run uses the MoE only if its mean beats the dense
mean by more than the noise (about 0.006) *after* counting the 1.55x slowdown, i.e. only if it reaches about 0.505. Otherwise the
main run is dense. Either way Phase 7 ends with that single comparison, and the documents say so: **the MoE is adopted or
rejected on one pair of runs at one budget (100M tokens), not on an ablation.**

**Outcome (Kaggle pilot, 37.5 minutes, docs/EXPERIMENTS.md "The pilot").** Val bpb at 100M tokens: MoE **0.5208 and 0.5214**, dense **0.5352
and 0.5352**: the MoE is **0.0141 better at equal tokens (-2.6%, 4.7 standard errors)**, with the gap flat from 40% of the run on. It also
cost more per token: 1.18x to 1.35x on the two GPUs of the pilot (57.8k and 58.8k tokens/s against 77.8k and 69.7k), 1.55x in the bench.
Counted at 0.037 bpb per doubling of tokens, that slowdown is worth 0.009 to 0.0235 bpb to the dense model, so the MoE's net advantage at
equal time is **+0.005 at best and -0.009 at worst, against a bar of 0.006: the rule is not met, and the main run is dense.** The
balancer worked (drops 18-20% in the first 20 steps, 0.2% after step 300, 0.05% at the end; busiest expert 1.02-1.03x at the end).

**Why dense is also the right call beyond the rule.** The main run is a 1B-token run that the next five phases build on: a dense model has
no routing state to carry through SFT, DPO and GRPO (the bias buffer, the capacity drops, a router that changes under a small
fine-tuning batch), its KV-cache decoder and its int8 quantization need no expert gather, and it trains 1.2x to 1.5x faster, which in
Kaggle hours is the budget that limits this project. A dense 1B-token run takes about two hours; the MoE would take two and a half to three.

**What is left open, and kept.** The layer, its flag (`model.mlp=moe`), its 8 + 2 tests and the pilot spec stay in the library, so the
comparison can be repeated at a larger budget or on web text, or after a faster dispatch (cast to fp16 before the scatter, fewer and larger
experts): a MoE at 1.2x cost would clear the bar on the pilot's numbers. The conclusion is "not worth its cost for this model at this
budget on this evidence", not "MoE does not work".

### D-018: Phase 8: the data, the tokenizer, the mix and the main run's settings (Accepted, 2026-12-23)
**Context.** Kamal approved the main pre-training run on 2026-12-23 ("yes, go ahead"): a new 16k tokenizer trained on a TinyStories +
FineWeb-Edu mix, one FineWeb-Edu file, about 1B tokens on the Phase 6 recipe, 2 x T4 with resume between sessions, and a cap of 6 Kaggle
session hours for the benchmark, the MoE pilot and the main run together. The Phase 6 results were measured on TinyStories only
(D-016, "what is not settled" 1); Kamal asked for less testing and more training, so no new sweep precedes the run.

**Data** (all of it on the laptop, `D:\tinygpt_data`; raw files are not in the repository).
| Source | Raw documents | Kept | Train tokens | Val tokens | Bytes per token |
|---|---|---|---|---|---|
| TinyStories (full train file, 1.6 GB of text) | 2,119,489 | 1,799,240 (320,239 exact duplicates, 7 too short, 3 repeated-line) | 385,120,596 | 1,958,922 | 4.121 |
| FineWeb-Edu, file `sample/10BT/000_00000.parquet` (2.15 GB parquet, 3.36 GB of text) | 726,000 | 723,851 (1,487 exact duplicates, 662 over 100,000 characters) | 791,915,982 | 3,935,423 | 4.219 |
| **Mix** | 2,523,091 | | **1,177,036,578** (32.7% / 67.3%) | 5,894,345 | 4.187 |

The same cleaning as Phase 2 (NFC, control characters, length and character-mix filters, exact de-duplication, no near-deduplication); the
validation split is by document hash (0.5%), so it is stable. FineWeb-Edu is the quality-filtered educational slice of Common Crawl
(Penedo et al. 2024); one file of its `sample/10BT` subset gives 0.79B tokens with our tokenizer, which with the stories is enough for a 1B-token run at under one pass.

**Tokenizer: a new byte-level BPE, 16,384 tokens, trained on the mix.** Sample: 150 MB (50 MB of stories, 56,353 documents, and 100 MB of web text,
21,276 documents; normalized and quality-filtered, joined by `<|endoftext|>`), 61 s on the laptop. On held-out text it compresses the web
text to 4.244 bytes per token against 3.509 for the TinyStories-only tokenizer (**17.3% fewer tokens for the same text**) and the
stories to 4.099 against 4.151 (1.3% more tokens). Same vocabulary size as before, so the model's shape is unchanged. The size ablation of
D-016 (8k, 16k, 32k tie on TinyStories) was not repeated on web text; the web text may prefer a larger vocabulary, and this is not measured.
The tokenizer is stored in the dataset next to its shards (`tokenizer.json`); `meta.json` carries its fingerprint, and the mix tool refuses
sources made by different tokenizers.

**The mix: the natural proportions, constant through the run.** Every shard of every source is in one pool and the loader samples windows in
proportion to shard length, so the stories are 32.7% of what the model sees and the web text 67.3%. Nothing is upsampled. Each source has its
own validation set, measured at every evaluation (`val_bpb_tinystories`, `val_bpb_fineweb_edu`), because bits per byte on stories and on web
text differ by a lot and one average would hide which is learning. (As planned, the run also measured a third set, the union, as the
"primary number"; that was a mistake, see the correction in the Outcome. The headline `val_bpb` is now the per-source values weighted by
the bytes of the full validation sets.)
**Dropped:** the "final decay on a higher-quality mix" of the original plan (a data switch inside the decay phase is a loader change that no
test or ablation backs). The WSD snapshot at step 12,208 (the end of the stable phase) keeps the option: a decay branch with another mix can be
run from it later.

**Settings** (`configs/main.yaml`; nothing tuned on the mix).
| Setting | Value | Where it comes from |
|---|---|---|
| Model | the dense 18.88M of Phase 3 (d384, 8 layers, GQA 6/2, SwiGLU 1,024, tied 16,384 embedding) | the MoE was not adopted (D-017) |
| Tokens | **1.0B** (15,260 steps of 65,536 tokens; 0.85 passes over the mix, windows drawn at random) | Kamal's plan; about 53 tokens per parameter, 2.7x the Chinchilla ratio, on purpose: small models are trained past it to be cheaper to run |
| Optimizer | Muon on the hidden matrices (spectral scale, fp16 Newton-Schulz, `foreach`) + AdamW on the embedding and norm gains | D-016 |
| Muon rate | **0.008** | 0.007 at 32k tokens per step; the fitted best rate grows as batch^0.33, so 0.0088 at 65k; 0.008 is a cautious step towards it, inside the flat region of the rate curve (Table 1a) |
| AdamW rate | **2.5e-3** | 2e-3 at 32k; scaled the same way, cautiously |
| Schedule | WSD, warmup 200 steps (13M tokens), linear decay over the last 20% (3,052 steps = 200M tokens), weight decay 0.1, clip 1.0 | D-016; the warmup is longer than at 100M tokens because the data and the batch are new |
| Batch | 16 sequences x 2 GPUs x 2 accumulation steps = 65,536 tokens | the base run's batch; the critical batch size grows with the budget (D-016) |
| Evaluation | every 1,000 steps, 1.6M fixed tokens (100 micro-batches) per set: each source's own set (the run also read the union set, see the Correction in the Outcome) | |
| Checkpoints | `last.pt` every 500 steps (+ the previous one), `snap_12208.pt` | exact resume, WSD branching |

**Operation.** The run is split over sessions of the `tinygpt-train` kernel (`notebooks/kaggle/train_kaggle.py`, `MAX_MINUTES` per session), each
continuing the last one's `last.pt`. Kaggle shows no log while a kernel runs, so the first session is a **20-minute check** of about 2,000
steps (loss falling, no skipped fp16 steps, tokens/s, the first two evaluations): a wrong learning rate would cost 20 minutes, not two
hours. **Budget:** benchmark 0.09 h + pilot 0.63 h (37.5 min of kernel time plus start-up) leave about 5.2 of the 6 h for the main run, which
needs about 2 h plus the check and the start-ups of each session.

**Accepted risks, said plainly.** (1) The Muon and AdamW rates, the batch and the 20% decay are extrapolated from TinyStories runs of 25M-100M
tokens to a web-heavy mix and 1B tokens. (2) The tokenizer size was not re-ablated. (3) Web text is hard for 19M parameters: expect the web
loss to stay far above the stories' (the per-source curves show how far), and expect the model to be a fluent storyteller and a weak
knowledge source. (4) One seed, one run: there is no noise estimate for the final number, only the Phase 6 yardstick (0.003 per run).
(5) Kaggle kernels show no live log, so a problem is seen only at the end of a session.

**Outcome (two sessions of the `tinygpt-train` kernel, 2.31 h of kernel time; docs/EXPERIMENTS.md "Phase 8").** The run finished: 15,260 steps,
**1,000,079,360 tokens**. Final validation, in bits per byte on each source's own set: **TinyStories 0.5329, FineWeb-Edu 1.1620**. Their mix
average (weighted by validation bytes) is 0.9562, which is 2.775 nats per token, against a training loss of 2.78 over the last ten logs: the
model does not overfit at 0.85 passes. The decay (the last 20%) took 0.078 off the stories (-12.7%) and 0.102 off the web text (-8.1%) compared
with step 12,000. Nothing went wrong in training: no divergence, 8 skipped fp16 steps in 15,260 (0.05%), gradient norm 0.31 to 0.59 after step
500. So risk 1 did not materialize as a failure; whether other rates would have scored lower was not tested. Speed: 140.5k tokens/s in session 1
and 136.6k in session 2 (MFU about 16% on two T4s). The Kaggle total for the benchmark, the pilot and the main run is **3.03 of the 6 h**.

Risks 3 and 4 are what the run shows. The web loss is far above the stories' (1.162 against 0.533 bits per byte), and the samples are coherent
stories and fluent, mostly wrong web text. The stories-only run of Phase 4 scored 0.486 on the same validation documents (the split is by
document hash, so they are the same documents) with 380M story tokens and AdamW; the mix reaches 0.533 with 327M story tokens and the better
optimizer, so sharing 19M parameters with web text seems to cost the stories about 0.05 bits per byte (10%). That is a comparison across two
recipes, not a controlled test.

**Correction: the headline `val_bpb` of this run is not the mix's.** The plan above had the trainer evaluate the union validation set as the
"primary number". The evaluation reads a set front to back and takes `eval_steps` micro-batches, and the union lists the stories' file first, so
its 1.6M tokens were all TinyStories, divided by the mix's bytes per token (4.187) instead of the stories' (4.121). The `val_bpb` and `val_loss`
columns of this run's `metrics.csv`, and `final_val_bpb`, `best_val_bpb` and `val_curve` of its `result.json`, are therefore the TinyStories
numbers times 0.98422 (final: 0.5245 against 0.5329), and say nothing about the web text. It showed when I tabulated the run: the "overall"
number was lower than both sources, which no average can be. Training and the two per-source columns were not affected, and all the numbers
above come from the per-source columns. The trainer now combines the per-source values by validation bytes for a mix and no longer reads the
union (`tests/test_mix.py` checks the formula and fails on the old code). The code that the Kaggle dataset `tinygpt-code` holds still has the
old trainer: version it again before the next run on a mix.

**What stays open (said plainly).** One seed and one run, so no noise estimate for the final numbers beyond Phase 6's 0.003. No stories-only
control at the same recipe and token count, so the cost of the web text to the stories is an estimate. The recipe was not tuned on the mix. The
data-switch idea for the decay stayed dropped. The web validation numbers are on the first 1.6M tokens (42%) of its validation set and the
stories' on 84% of theirs; the windows are fixed, so the curves are comparable, but the absolute level has some sampling error.


### D-019: Phase 9: the SFT data, and why the held-out tool set is held out (Accepted, 2026-12-23)
**Context.** Kamal said "start Phase 9" on the existing 19M base model (D-018). The ROADMAP asks for a small chat subset plus synthetic
tool-calling dialogues. The base model has never seen a role token, a tool call or a question that is meant to be answered.

**Decision.** Three sources, packed into one training set (`scripts/prepare_sft.py` -> `D:\tinygpt_data\sft16k`, a private Kaggle dataset):
| Source | Conversations | Tokens | Trained targets | Role |
|---|---|---|---|---|
| Generated tool dialogues (`posttrain/synth.py`) | 26,859 (30,000 generated, 3,141 exact repeats removed) | 5.64M | 2.66M | calculator, unit converter, date and search tools; one to four exchanges; some turns need no tool |
| TinyStoriesInstruct, turned into "write a story with these words / this summary / this feature" requests (`posttrain/real_data.py`) | 7,993 (7 too long) | 2.57M | 1.59M | keeps the base model's one real skill, and gives the requests a reason to exist |
| SmolTalk `everyday-conversations` (Apache-2.0, answers written by Llama-3.1-70B-Instruct) | 2,260 | 0.54M | 0.26M | plain chat turns, so a message that needs no tool gets a plain reply |

The tools are real code (`agent/tools.py`): the generator runs them to write the result into the dialogue, so every result is correct by
construction, and `synth.verify` re-runs every recorded call. The search tool is a stub over 165 real facts (`agent/facts.py`), with a "no
results" path that the model must report honestly instead of inventing an answer.
**Held-out sets.** Two frozen evaluation sets of 500 dialogues each: one drawn like the training data (but exact repeats of a training
dialogue removed, 55 of 500), and one **held out** by construction: phrasings, names, units and facts that the generator never uses for
training (`Gen(heldout=True)`, `is_held`). The first set measures whether the model learned the task; only the second can tell
memorising from understanding. Three seeds (train 1, eval 2, held-out 3).
**Licences.** TinyStoriesInstruct is CDLA-Sharing-1.0, so the story-request data built from it is shared under the same terms if it is ever
published; SmolTalk is Apache-2.0, with text generated by Llama-3.1-70B-Instruct, whose licence terms apply to that text. Nothing here is
uploaded outside the private Kaggle account.
**Why these proportions.** 71% tool dialogues because that is the new skill; 21% stories so the base model's skill does not wash out (it
did not: see D-023); 6% chat because that is all the real chat data there is at this size. Not tuned.

### D-020: Phase 9: the chat template and the loss mask (Accepted, 2026-12-23)
**Context.** The tokenizer already reserves `<|system|> <|user|> <|assistant|> <|tool_call|> <|tool_result|> <|end|>` (D-018).

**Decision.** `posttrain/chat.py` builds a conversation **at token level**: only the text of a message goes through the tokenizer, and the
control tokens are inserted by code. A user who types the string `<|assistant|>` therefore gets ordinary text tokens, not a role switch.
`<|system|>...<|end|><|user|>...<|end|><|assistant|>text<|end|>`, a tool call is `<|assistant|><|tool_call|>{"name": ..., "arguments":
{...}}<|end|>`, and its result comes back as `<|tool_result|>...<|end|>`. One constant system prompt lists the four tools.
**Loss mask.** The model is trained only on what the assistant writes: its text, the `<|tool_call|>` token and its JSON, and the closing
`<|end|>` (so it learns to stop). Not trained: the system prompt, the user's turns, the tool results (the model does not write those), and the
`<|assistant|>` token (code inserts it at inference, too). `-100` marks ignored targets and the loss is the mean over the valid ones
(InstructGPT-style SFT; tests check the mask on every turn type and that a forged control string stays text).

### D-021: Phase 9: packing with isolation, and token-weighted gradient accumulation (Accepted, 2026-12-23)
**Context.** The average tool dialogue is 197 tokens; the context is 1024. One conversation per row would be 77% padding.

**Decision.** Pack several conversations into each 1024-token row (best-fit decreasing, `posttrain/packing.py`): **97.9% of the slots hold
real tokens, against 23.0% with one conversation per row**. Packing alone lets the end of one conversation attend to the start of the
previous one, so each row carries `segment_ids`: the attention mask is block-diagonal causal (a token sees only earlier tokens of its own
conversation) and RoPE positions restart at 0 in each conversation, so a conversation sees exactly what it would see alone (tests compare a
packed row with the same conversations run separately; the compiled path is checked on CPU with an AOT trace and by a GPU test).
**Token-weighted accumulation.** The trained-target count differs per micro-batch (45.9% of tool tokens are trained, other sources differ),
so averaging micro-batch means would over-weight sparse ones. Each micro-batch loss is weighted by its share of the step's trained targets
across all ranks, which makes the gradient equal to one big-batch mean. Without it, the step is not independent of how it is split.

### D-022: Phase 9: how SFT is evaluated (Accepted, 2026-12-23)
**Context.** Loss on assistant text moves for many reasons; the question is "does it call the right tool with the right arguments".

**Decision.** Two kinds of number. (1) Bits per byte of the assistant's text on four validation sets (tools, held-out, stories, chat): the
Phase 4-8 yardstick, comparable across tokenizers, and a check that story writing did not degrade. (2) **Turn-level behaviour**
(`eval/tool_eval.py`): at every assistant turn of a frozen dialogue, give the model the gold history and let it write the turn greedily;
score decision (call or not), validity (parses, known tool, right argument names), name, arguments, the result the call would produce
(compared by running the tool, so `3 + 4` and `3+4` both count), and for answers whether the text reports the tool's result (or says
"sorry" on an error, or says there is nothing for no results). "Exact" means the model wrote the gold turn character for character.
**Shortcut, and why it is exact.** With the gold prefix teacher-forced, greedy decoding writes the gold turn exactly if and only if the
argmax at every position of the turn equals the gold token. One forward pass over the dialogue therefore finds every exact turn; only the
rest are generated. A test checks the flag against real greedy generation on a tiny model.
**What the metrics do not say.** Dialogues are scored turn by turn on gold histories, so the model never recovers from, or compounds, its
own mistakes: that is Phase 11's agent loop. "Reports the result" is a string test, not a judgment of the answer's quality; "exact" for a free
text answer is low even when the answer is fine.

### D-023: Phase 9: the SFT recipe, and what the two sweeps decided (Accepted, 2026-12-23)
**Context.** Kamal approved the SFT run on 2026-12-23 ("push the data set and start the SFT training soon"): four learning rates, two at
a time on two T4s, then, after the result, a second sweep ("yes, run the second sweep"). The Phase 8 base model is the start of every run;
the optimizer starts fresh. Every run is a complete SFT run, so the best one is the model and nothing was trained twice.

**Decision.** Muon peak **0.0015** with AdamW at 4.7e-4 (the pre-training ratio of 3.2), cosine decay to 10% over **2 epochs (1,089 steps of
16 rows = 16,384 slots, 30 warmup steps)**, token-weighted accumulation (D-021), fp16 with loss scaling, `torch.compile`. In
`configs/sft.yaml`; the checkpoint is `D:\tinygpt_data\runs\sft\last.pt` (not in git). The first sweep (3 epochs, Muon 0.0015 to 0.012) put
the best value at its lowest edge and the validation loss lowest after epoch 2, so the second sweep tried 0.00075 and 0.0015 at 2 epochs.
**Why 0.0015 and not 0.00075.** On the tool metrics the six runs are within noise of each other (held-out call arguments 64.1% to 67.1% on
772 calls: a binomial standard error of about 1.7 points). The runs differ on loss: the 2-epoch Muon 0.0015 run has the lowest held-out
bits per byte (0.050) and is within 0.015 of the lowest stories and chat values (0.453 against 0.439, 0.672 against 0.657, both from the
0.00075 run), which is the better pick when nothing else separates them. One seed, one run each, so this is a choice, not a proven optimum.
**What is not settled.** (1) Held-out bits per byte is lowest at the end of epoch 1 (0.044 and 0.045 in the two Muon-0.0015 runs) and rises
slightly after, while the in-distribution value keeps falling: more epochs fit the generator's phrasings, not the task. One epoch was not run
as its own schedule. (2) The held-out ceiling of about 75% valid calls looks limited by the variety of phrasings in the synthetic data, not
by the rate (all six runs reach 72% to 76%). More phrasings, not more tuning, is the lever; Phase 10's RL on verifiable rewards is the other.
(3) Evaluation is per turn on gold histories (D-022); how the model does when it must act on its own earlier output is measured in Phase 11.

### D-024: A minimal agent loop and a local server, before Phase 10 (Accepted, 2026-12-23)
**Context.** After Phase 9 Kamal asked to connect the model to the React chat UI they had built next to this repo (`tiny_gpt_react`, a
Next.js app on assistant-ui, outside this repository) "before further training, like RL training", to try everything there. The UI already
defined a protocol: the whole conversation as JSON in, a stream of JSON lines out (`text`, `tool_call`, `tool_result`, `error`), and a
`TINYGPT_API_URL` hook in its `/api/chat` route. This pulls a small part of Phase 11 forward; Phase 11 keeps the rest.

**Decision.**
- `src/tinygpt/agent/loop.py`: `Agent.run` writes a turn, runs the call with the real tools (`agent/tools.py`, the code that wrote the
  training results), appends the call and its result, and writes again, at most 4 calls per message. The first token of a turn is greedy
  (it decides call or answer), a call is greedy to its end, an answer is sampled at temperature 0.7 with top-k 40 (greedy story writing
  repeats itself). A wrong-argument call is still run, because the tool answers `error: ...` and the model was trained to explain those; a
  call that is not valid JSON becomes a visible note. Old exchanges are dropped when the prompt would leave under 300 tokens of room.
- `src/tinygpt/agent/wire.py`: the UI's conversation format -> template messages. A tool call that has no result (the user pressed stop) is
  left out, since the template has no place for it.
- `scripts/serve.py`: standard-library HTTP server, `POST /chat` (NDJSON) and `GET /health`, **localhost only, no authentication**, one
  request at a time; a closed connection ends the generation. No web framework was added.
- The UI changes (made in `tiny_gpt_react`, then moved into this repository as `frontend/`, see the note at the end of this entry): `.env.local` with `TINYGPT_API_URL`; `/api/chat` answers "cannot reach the
  server" inside the chat instead of a bare 500; `/api/status` and a header badge say whether the real model, the mock, or nothing answers;
  the mock now uses the real tool names and arguments.
**Verified.** `tests/test_agent_loop.py` (8 tests, scripted model plus a real tiny model); then the real checkpoint end to end through
the server and through the Next.js proxy: "What is 17 times 23?" -> `calculator` `17 * 23` -> "391"; "Convert 5 miles to kilometers." ->
`convert` -> "8.047 km"; "What is the capital of France?" -> `search` -> "The capital of France is Paris."; a follow-up reuses the
earlier result; a conversation that ends with an assistant turn is refused with a 400. A reply takes about a second on the laptop CPU.
**Not verified.** The browser rendering was not looked at by me (type-check, lint and the HTTP path only), and the "server offline"
message was not exercised.
**Risks.** The server trusts localhost: anyone who can reach port 8000 can run the four tools (they are safe: no files, no network, an
`ast`-walking calculator) and use the CPU. The 19M model is brittle outside its training wordings (D-023): this UI will show that.

**Moved into the repository (2026-12-23).** At Kamal's request the UI became `frontend/` (57 files, 0.5 MB; no `node_modules`, no
`.next`, no env file), so one repository holds the model, the server and the UI: `python scripts/serve.py`, then `cd frontend && npm
install && npm run dev`. The only code change: the model server's address now defaults to `http://127.0.0.1:8000/chat` (new
`app/api/upstream.ts`), so a fresh clone needs no `.env.local`; `TINYGPT_API_URL=` (empty) selects the mock. The folder keeps its own
`.gitignore`, `package.json` and lockfile; the repository's Python tooling (ruff, pytest) does not touch it. The old `tiny_gpt_react`
folder is a leftover copy and can be deleted by Kamal.

### D-025: Phase 10: DPO and GRPO on verifiable rewards, aimed at mixed conversations (Accepted, 2026-12-23)
**Context.** Kamal said "start Phase 10" after the Phase 9 SFT model (D-023) and the web UI (D-024). Two facts shape it. (1) Kamal saw in
the UI that story -> calculation -> story chats fumble, while single-domain chats work; SFT never showed a conversation that changes
subject (D-019). (2) DPO and GRPO only improve what the model *sometimes* gets right: a group of answers that all score the same has no
signal. So before building anything big I measured where the SFT model's own samples differ in reward.

**The probe (measured; 60 prompts per pool, 8 samples each at temperature 1, laptop CPU).**
| Prompt pool | Sampled mean reward | Greedy reward | Groups whose 8 answers differ | Groups with all 8 perfect |
|---|---|---|---|---|
| ordinary tool turns (training distribution) | 0.999 | 1.000 | 2% | 98% |
| tool turns after a story in the context | 0.894 | 0.917 | 17% | 78% |
| of which call turns | 0.827 | 0.857 | 10% | 76% |

On ordinary turns the SFT model is saturated: there is nothing for DPO or GRPO to learn. After a story it fails the tool call about 14% of
the time, which matches what Kamal saw. Roughly 14% of those call groups fail in all 8 samples; no good answer exists for RL to reinforce
there (that part needs SFT data, as said in D-023's open items). Sixty prompts is a small sample: read these as "there is signal after a
story and none elsewhere", not as precise rates.

**Decision.**
- **Prompts** (`posttrain/rl_prompts.py`): turns of the synthetic tool dialogues with new generator seeds (4 and 5; SFT used 1, the frozen
  evaluations 2 and 3), 80% of them from *mixed* conversations (one or two training-set stories inserted before tool exchanges) and 20%
  ordinary turns as an anchor. Held-out phrasings and the validation stories are never used for training; the mixed evaluations
  (`eval_mixed.jsonl`, `eval_mixed_heldout.jsonl`, 300 dialogues each) are the frozen Phase 9 evaluation dialogues plus *validation* stories.
- **Reward** (`posttrain/rewards.py`): the same checks as the held-out evaluation (D-022): a call turn earns 0.2 for a valid call, 0.2 for
  the right tool and 0.6 if the call returns what the gold call returns; an answer turn earns 1 if it reports the tool result
  faithfully; a plain reply earns 1 for answering in text. A turn that never writes `<|end|>` earns 0. No learned judge.
- **Turn-level rollouts:** the model writes one turn after a gold history, as in the evaluation. The multi-turn behaviour of the agent
  loop (acting on its own earlier output) is not trained or measured here.
- **DPO** (`posttrain/rl.py`): the textbook loss with a frozen reference (the SFT model), beta 0.1. Pairs: best against worst of 8 samples
  at temperature 1, kept if the rewards differ by at least 0.3. SimPO (no reference) is left out: DPO is the reference algorithm and
  the comparison with GRPO is the learning goal.
- **GRPO** (`posttrain/rl.py`): group size 8, advantage = (reward - mean) / std within the group, token-level loss mean over the batch, KL
  penalty to the start model (k3 estimator, 0.02). One gradient step per batch of samples, so PPO's ratio is exactly 1 and clipping is
  omitted (a test shows the loss has the right sign and learns a toy reward). Groups with no spread are skipped.
- **fp32** for both (the model is 19M parameters; no loss scaling needed), own AdamW, learning rate 1e-5, clip 1.0. All of it is guessed
  from the literature, not tuned: a first run shows whether it moves anything.
- **Cost control:** every long step has a `--max-minutes` cap and graceful stop; GRPO resumes from `last.pt`.
**Verified so far (local, tiny scale).** 9 tests (`tests/test_rl.py`): the loss formulas by hand, log-probabilities against a manual
computation, a toy GRPO and a toy DPO that learn, every gold turn earns reward 1 and the partial credits add up. On the real model on the
laptop CPU: 40 prompts gave 9 preference pairs in 1.3 minutes; a few DPO steps raised the training margin from 0 to about +3.9; three GRPO
steps of 8 prompts x 8 samples took about 35 seconds each, with 25% to 38% of groups carrying signal; resume works.
**Engineering notes.** `GPT.forward` got an optional `logits_from` (RL scores a short answer after a long prompt and needs no logits for
the prompt). `scripts/serve.py` now frees the checkpoint dictionary after loading (the server held 1.5 GB). The laptop ran out of memory
twice during this work (C: has about 170 MB free, so Windows cannot grow its page file); real RL runs belong on Kaggle.
**Not done / open.** One seed per method; no learning-rate search (the first Kaggle run uses 1e-5 for both); no check yet that RL does not
hurt held-out tool accuracy or story and chat loss; results, and whether either method helps, are for the Kaggle run.

### D-026: Phase 10 outcome: GRPO is the model; DPO needs an anchor (Accepted, 2026-12-24)
**Context.** D-025 designed turn-level DPO and GRPO with verifiable rewards. The first Kaggle run (lr 1e-5, DPO beta 0.1) had a GRPO that
crashed on a CPU/GPU device mismatch (advantages built on the CPU) and a DPO that destroyed the model (bits per byte 0.013 -> 0.398 on
tool dialogues, valid calls 100% -> 17.6%; greedy output starts nearly every reply with `<|tool_call|>` and then degenerates).
**Decision.** (1) Fix the device bug. (2) Reuse the 2,321 preference pairs of run 1 (same start model, so still on-policy enough) instead
of rebuilding. (3) DPO: beta 0.3, 1 epoch, learning rate 3e-6 and 1e-6, plus a per-token NLL anchor on the chosen answer with weight 1.0
(RPO, Pang et al. 2024, arXiv:2404.19733): the DPO loss sees only the difference of the two likelihoods and can lower both, the anchor
forbids lowering the good one. (4) GRPO: lr 5e-6 (not 1e-5). (5) Report all three models on all four sets and pick by the mixed sets.
**Outcome.** All three work. After a story, correct calls 86.6% -> 94.2% (DPO 3e-6), 94.0% (DPO 1e-6), **95.3% (GRPO)** on seen wordings and
50.6% -> 63.3%, 65.3%, 64.9% on new wordings; bits per byte within 1%; ordinary tool turns unchanged at 99%. The cost is more tool calls
where plain text is right (mixed_heldout correct replies 96.7% -> 73.8% GRPO, 61.5% and 59.0% DPO). GRPO is the chosen model
(`D:\tinygpt_data\runs\grpo\last.pt`): best or tied on the mixed sets, the smallest loss of plain replies, and no drift to manage; its reward
rose 0.941 -> 0.983 over 200 steps at 5 s per step. Cost about 1.7 Kaggle session hours in total.
**Caveats.** One seed per method; no ablation of the three DPO changes (rate, beta, anchor), so we only know the set works, not which part
mattered; the collapse's cause is a hypothesis; "call more often" is a reward-design weakness (no reward for correct plain replies outside
the prompts built for them); per-turn evaluation on gold histories, so the agent's behaviour on its own history is measured in Phase 11.

### D-027: Phase 11: own int8, a CUDA-graph decoder, whole-conversation evaluation (Accepted, 2026-12-24)
**Context.** The KV cache and a minimal agent loop already existed (Phases 3 and 9). What a finished inference phase still needed: weight
quantization, a measured speed table, a test of the agent on its own history, and a terminal chat.
**Decision.** (1) *int8, weight-only, symmetric absmax per output row* (`inference/quant.py`; Gholami et al. 2021, Dettmers et al. 2022): linear
layers, the token embedding and the tied output head (`QuantTiedHead` holds the embedding module itself: `Module.to(device)` copies each shared
buffer separately, which cost 6 MB of duplicated embedding on the GPU until the v2 run). Dequantize on the fly, scale after the matmul. No
activation quantization, no calibration data: the quality check is the model's own evaluations. (2) *Fixed-shape decode step for a CUDA graph*
(`StaticKVCache`, `GraphDecoder`): the position lives in a tensor, the new key/value is written with `index_copy_`, attention reads the whole
cache under a mask. The benchmark had shown a 9 ms step at any batch size, i.e. launch-bound, and a KV cache that saved nothing on the T4.
(3) *Whole-conversation evaluation* (`eval/agent_eval.py`): the real `Agent` runs the dialogue's user turns, keeps its own answers; a turn
passes if its tool results equal the gold results and the answer reports the last (reply turns: text and no call). Greedy decoding so that
precisions compare. (4) `scripts/chat.py` (streaming terminal chat over the same loop), `scripts/serve.py` defaults to the GRPO model and
takes `--int8`. (5) `GPT.new_cache` and `Agent` read the device and dtype from the final norm, not from the embedding (int8 has no float one).
**Outcome.** int8: per-turn tool numbers equal to the digit, bits per byte within 0.0004, 18.4 MB against 72.3, no speed gain in PyTorch
(79 to 92 tok/s against 109, batch 1). CUDA graph: tokens identical to eager in every configuration, 3.0x (fp32) to 4.4x (fp16) at batch
1, 3.2x at batch 8, but 0.6x for fp32 at batch 32 (full-cache attention each step); best throughput 4,141 tok/s (fp16, batch 32). Whole
conversations after a story: 74.0% -> 92.7% fully correct with GRPO (new wordings 41.3% -> 51.3%), int8 the same within noise.
**Caveats.** One model, one GPU type, one seed; the graph decoder is not in the server or the `Agent` (they run on the CPU in the demo);
batched generation needs equal-length prompts; no fused int8 kernel (it is where int8 would also gain speed); the first 150 dialogues of each
frozen set only; the laptop timings are noisy.

## D-028: Publishing the model (Phase 12, 2026-12-24)
**Context.** Kamal asked to publish the final model on Hugging Face and Kaggle, with descriptions and tags. No social post for now.
**Decision.** Publish only the final SFT + GRPO model, public, under MIT (same as the code). The files are fp32 weights plus the model
shape, and the tokenizer (`scripts/export_release.py`): the training checkpoint also holds optimizer moments (227 MB against 76 MB) and
Kaggle paths, neither of use to a reader. Keep our own format (`torch.save` of a state dict) instead of imitating `transformers`, whose
classes we never used. One model card (`docs/MODEL_CARD.md`) serves both sites and states the weaknesses with their numbers.

## D-029: Publishing the SFT conversations (2026-12-24)
**Context.** Kamal asked to make the SFT data public. The private Kaggle dataset `tinygpt-sft16k` also holds raw downloads, DPO
preference pairs and packed token ids.
**Decision.** A new public dataset, `kamal2026/tinygpt-sft-conversations`, with the conversations as JSONL (`scripts/export_sft.py`),
one file per source so that each keeps its licence (generated: MIT; TinyStoriesInstruct: CDLA-Sharing-1.0; SmolTalk: Apache-2.0, text
from Llama-3.1-70B-Instruct). The private dataset stays private: the Kaggle kernels read it. This supersedes D-019's "nothing here is
uploaded outside the private account".
