# Experiments log

Every run that informs a decision goes here. Raw logs live in `runs/<run_name>/` (git-ignored);
this file is the curated record.

**Primary metric:** validation bits-per-byte (bpb), which is comparable across tokenizers.
Also report val loss (nats/token), tokens/s, peak memory, and wall-clock.

## Run log

| Date | Run | Config / diff | Hardware | Tokens | Val bpb | Val loss | Tok/s | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-12-22 | tokenizer-16k | BPE, 16,384 vocab, 100 MB TinyStories | laptop i3-N305 | n/a | n/a | n/a | n/a | train 26 s; 4.19 bytes/token on 19 MB held-out; encode 2.9 MB/s/process; round-trip exact |

## Benchmarks (Phase 5)

| Change | Hardware | Tok/s | MFU | Peak mem | Δ vs previous |
|---|---|---|---|---|---|
| | | | | | |

## Ablation tables (Phases 6–7)

Fixed-token comparison at N tokens, plus fixed-time comparison at T minutes. ≥ 2 seeds where affordable.

| Variant | Params (total/active) | Val bpb @ N tok | Val bpb @ T min | Verdict |
|---|---|---|---|---|
| | | | | |
