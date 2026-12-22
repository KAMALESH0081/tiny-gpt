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

