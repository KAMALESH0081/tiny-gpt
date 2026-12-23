# Notebooks

Kaggle launchers only: they find the datasets, copy the shards to local disk, then call `scripts/`. No model or training
logic lives here (it is all in `src/tinygpt/`). See docs/SETUP.md, section 3, for the datasets and the commands.

| Folder | Kernel | Purpose |
|---|---|---|
| `kaggle/` | `tinygpt-train` | one real training run, 1 or 2 GPUs, resumable |
| `kaggle_sft/` | `tinygpt-sft` | Phase 9: SFT learning-rate sweep from the base model, then tool-call evaluation of each run |
| `kaggle_bench/` | `tinygpt-bench` | short benchmarks + GPU tests (synthetic tokens, minutes, not hours) |
| `kaggle_sweep/` | `tinygpt-sweep` | Phase 6 sweeps: `SWEEPS` lists the spec files, `MAX_MINUTES` caps the whole session; one run per GPU |
