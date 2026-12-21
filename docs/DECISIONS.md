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

### D-005: Clarifications to the from-scratch rules (Proposed: needs Kamal's OK)
1. `torch.distributed` (DDP, all-reduce) is allowed. It is PyTorch-level, like autocast.
2. `torch.amp.GradScaler` is allowed at first; writing our own scaler is a stretch goal.
3. Downloading raw datasets with `huggingface_hub`/`datasets` is allowed **only for fetching
   files**; all processing (cleaning, dedup, tokenizing) is our own code.
4. `torch.profiler` and TensorBoard's `SummaryWriter` are allowed (tooling, not model logic).
