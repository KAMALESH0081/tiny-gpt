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
