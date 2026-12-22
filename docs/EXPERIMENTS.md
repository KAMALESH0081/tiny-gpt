# Experiments log

Every run that informs a decision goes here. Raw logs live in `runs/<run_name>/` (git-ignored);
this file is the curated record.

**Primary metric:** validation bits-per-byte (bpb), which is comparable across tokenizers.
Also report val loss (nats/token), tokens/s, peak memory, and wall-clock.

## Run log

| Date | Run | Config / diff | Hardware | Tokens | Val bpb | Val loss | Tok/s | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-22 | tokenizer-16k | BPE, 16,384 vocab, 100 MB TinyStories | laptop i3-N305 | n/a | n/a | n/a | n/a | train 26 s; 4.19 bytes/token on 19 MB held-out; encode 2.9 MB/s/process; round-trip exact |
| 2026-12-22 | data-sample | 100 MB TinyStories, clean + exact + near dedup, 16k tok | laptop i3-N305, 4 workers | 24.4M | n/a | n/a | n/a | 116,446 docs: 1,100 exact dups, 0 near dups; 1.5 MB/s end-to-end (near-dedup bound); loader 3.3M tok/s |
| 2026-12-22 | data-tinystories-full | full TinyStories train, clean + exact dedup, 16k tok | laptop i3-N305, 6 workers | 382.1M (380.1M train / 1.9M val) | n/a | n/a | n/a | 2,119,489 docs: 320,239 exact dups, 7 too short, 3 repeated lines; 4.18 bytes/token; 245 s (6.5 MB/s) |
| 2026-12-22 | smoke-kaggle-t4 | base 18.9M, WSD lr 3e-3, 65,536 tok/step, fp16 + loss scaling | Kaggle Tesla T4 (1 of 2 GPUs) | 12.9M (197 steps, stopped by 20-min budget) | 1.240 @ step 100 | 3.588 @ step 100 | 4.4k → 29.5k (rising, cold data reads) | train loss 8.59 @ step 10 → 2.84 @ step 190; 0 skipped fp16 steps; grad norm 0.4-0.5 |
| 2026-12-22 | **base-tinystories** | base 18.9M, WSD lr 3e-3 (200 warmup, 20% decay), 65,536 tok/step, fp16 + loss scaling, seed 1337 | Kaggle Tesla T4 (1 of 2 GPUs) | 380.1M (5,800 steps, 1 epoch) | **0.486** | 1.406 | 45.3k avg (8,436 s) | val bpb: 0.824 @250, 0.619 @1000, 0.570 @2000, 0.551 @3000, 0.540 @4000, 0.519 @5000, 0.486 @5800; train loss 1.37 at end; 0 skipped fp16 steps. Checkpoint: D:\tinygpt_data\runs\base-tinystories\last.pt |
| 2026-12-22 | smoke-kaggle-t4-resume | same run, resumed from step-197 checkpoint (previous kernel output attached) to step 400 | Kaggle Tesla T4 (1 of 2 GPUs) | 26.2M (400 steps) | 0.735 @ step 400 (0.944 @ 200, 0.822 @ 300) | 2.127 @ step 400 | 46.6k steady (data copied to /tmp first) | train loss 2.11 @ step 400; 0 skipped fp16 steps; run took 291 s after resume |

## Model facts (Phase 3, default `configs/base.yaml`)

| Item | Value |
|---|---|
| Total parameters | 18.88M (embedding 6.29M = 33%, attention 3.15M = 17%, SwiGLU MLP 9.44M = 50%) |
| KV cache, fp16 | 4.0 KiB/token with GQA (12.0 KiB/token with 6 KV heads), 4 MiB per 1024-token sequence |
| Attention implementations | manual vs SDPA max logit difference 1.6e-6 |
| KV cache vs full recompute | max logit difference 1.7e-6 (150-token prefill + 50 single-token steps) |
| CPU fwd+bwd (laptop, 512 tokens) | 0.66 s (~780 tok/s): GPU numbers come in Phase 4-5 |

## Benchmarks (Phase 5)

MFU uses the PaLM formula (151 MFLOPs/token for the base model, `tinygpt.utils.perf`) against the T4's 65 TFLOPS fp16
peak. Synthetic tokens, 65,536 tokens/step, 20 timed steps after 5 warmup steps (`scripts/bench.py`, Kaggle kernel
`tinygpt-bench`, torch 2.11 + cu130). All rows are one T4 (the second T4 is idle until DDP lands).

| Change | Hardware | Tok/s | MFU | Peak mem | Δ vs baseline |
|---|---|---|---|---|---|
| Baseline: eager, SDPA, micro-batch 16 x accum 4 | T4 x1 | 47,221 | 11.0% | 7.00 GB | n/a |
| Micro-batch 8 x accum 8 | T4 x1 | 43,219 | 10.0% | 3.67 GB | -8.5% |
| Micro-batch 32 x accum 2 | T4 x1 | OOM | | >15 GB | n/a |
| Manual attention instead of SDPA | T4 x1 | 23,592 | 5.5% | 11.51 GB | -50% |
| `torch.compile` | T4 x1 | 83,384 | 19.4% | 3.70 GB | **+77%** |

Where the baseline step goes (wall time, synchronised phases): forward 32%, backward 67%, grad clip 0.2%,
optimizer 0.7%. Profiler (3 steps): matmul (`aten::mm`) is only ~20% of GPU time; elementwise `mul` ~20%,
dtype-cast copies ~16%, memory-efficient attention backward ~11%. The CPU spends 45% of its time waiting on a full
command queue ("Command Buffer Full"), i.e. the GPU is the bottleneck, not kernel launches.

## Ablation tables (Phases 6–7)

Fixed-token comparison at N tokens, plus fixed-time comparison at T minutes. ≥ 2 seeds where affordable.

| Variant | Params (total/active) | Val bpb @ N tok | Val bpb @ T min | Verdict |
|---|---|---|---|---|
| | | | | |
