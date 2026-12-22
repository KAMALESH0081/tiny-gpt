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

## Model facts (Phase 3, default `configs/base.yaml`)

| Item | Value |
|---|---|
| Total parameters | 18.88M (embedding 6.29M = 33%, attention 3.15M = 17%, SwiGLU MLP 9.44M = 50%) |
| KV cache, fp16 | 4.0 KiB/token with GQA (12.0 KiB/token with 6 KV heads), 4 MiB per 1024-token sequence |
| Attention implementations | manual vs SDPA max logit difference 1.6e-6 |
| KV cache vs full recompute | max logit difference 1.7e-6 (150-token prefill + 50 single-token steps) |
| CPU fwd+bwd (laptop, 512 tokens) | 0.66 s (~780 tok/s): GPU numbers come in Phase 4-5 |

## Benchmarks (Phase 5)

| Change | Hardware | Tok/s | MFU | Peak mem | Δ vs previous |
|---|---|---|---|---|---|
| | | | | | |

## Ablation tables (Phases 6–7)

Fixed-token comparison at N tokens, plus fixed-time comparison at T minutes. ≥ 2 seeds where affordable.

| Variant | Params (total/active) | Val bpb @ N tok | Val bpb @ T min | Verdict |
|---|---|---|---|---|
| | | | | |
