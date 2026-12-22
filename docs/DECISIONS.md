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
