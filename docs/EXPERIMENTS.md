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
| 2026-12-22 | ddp-smoke-t4x2 | base 18.9M, same config and seed as base-tinystories (lr plateau, no decay), **torch.compile + 2-GPU data parallel** | Kaggle Tesla T4 x2 | 16.4M (250 steps) | 0.821 @ 250 | 2.377 @ 250 | **160.9k steady** (steps 20-250, 3.4x the first run) | first run had val bpb 0.824 / loss 2.384 at step 250; train loss within 0.03 of it at every logged step (identical to 4 decimals through step 50); 0 skipped fp16 steps; compile took ~30 s |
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

Round 2 (a different Kaggle session; same code except data-parallel support, 20 timed steps, 2 x T4 visible):

| Change | Hardware | Tok/s | MFU | Peak mem / GPU | Notes |
|---|---|---|---|---|---|
| Baseline (eager) | T4 x1 | 48,133 | 11.2% | 7.00 GB | session-to-session spread is a few percent (round 1: 47,221) |
| `torch.compile` | T4 x1 | 89,841 | 20.9% | 3.70 GB | **1.87x** the baseline of the same session; first step (compile) 28 s |
| `torch.compile`, micro-batch 32 x accum 2 | T4 x1 | 85,539 | 19.9% | 7.04 GB | bigger micro-batches do not help (-5%) |
| Baseline (eager), data parallel | T4 x2 | 87,975 | 10.2% | 7.00 GB | **1.83x** of 1 GPU (91% scaling); all-reduce = 2.7% of the step |
| `torch.compile`, data parallel | T4 x2 | **163,307** | 19.0% | 3.70 GB | **1.82x** of 1 GPU; all-reduce = 4.9% of the step; first step 33 s |

Net effect so far: 47.2k -> **163.3k tok/s (3.5x)**. One epoch of TinyStories (380M tokens) would take about 39 minutes
instead of the 2.34 hours the first run took. MFU for 2 GPUs is measured against 2 x 65 TFLOPS. NCCL ran on the PCIe
T4 pair with only a harmless "GDRCopy not available" warning.
Phase shares for the compiled 2-GPU step: forward 25.6%, backward 66.5%, all-reduce 4.9%, grad clip 0.7%, optimizer 2.4%.

**GPU parity tests on the T4** (`tests/test_gpu.py`, first run): the compiled training step trains (loss drops by more than 1 in
15 steps on one batch, 0 skipped fp16 steps) and the compiled loss equals the eager loss to 5 decimals (9.78195 vs 9.78195).
Two checks failed, and the cause was the test, not the model: it ran the fp16 backward pass *without loss scaling*, so small
gradients underflowed (cosine to the fp32 gradient 0.962; compiled vs eager 0.99898, just under my 0.999 bar). The test now
scales the loss like the trainer does and compares compile against the fp32 gradient, not against another fp16 run;
the corrected numbers come from the next round.

Round 3 (third Kaggle session, 2 x T4 visible). **GPU tests: 3 passed.** fp16 autocast vs fp32: loss 9.78195 / 9.78194,
gradient cosine 0.999999, norm ratio 1.0000. `torch.compile` vs eager: identical loss (9.78195), cosine to the fp32
gradient 0.999999 for both, eager vs compiled 0.999999. So both speed-ups are faithful, and the round-2 failures were the test.

| Variant | Hardware | Tok/s | MFU | Peak mem / GPU | Verdict |
|---|---|---|---|---|---|
| Baseline (eager) | T4 x1 | 46,832 | 10.9% | 7.00 GB | reference of this session |
| `optim.foreach` (multi-tensor AdamW + clip) | T4 x1 | 43,724 | 10.2% | 7.00 GB | no gain (see below) |
| `model.ce_chunk_tokens=4096` | T4 x1 | 40,730 | 9.5% | 4.30 GB | -2.7 GB, but -13% speed |
| chunked loss + micro-batch 32 x accum 2 | T4 x1 | 40,764 | 9.5% | 7.50 GB | fits now (OOM before), no faster |
| `model.checkpoint_blocks` | T4 x1 | 35,970 | 8.4% | 4.06 GB | -2.9 GB, -23% speed (the expected extra forward) |
| `torch.compile` | T4 x1 | 77,694 | 18.1% | 3.70 GB | 1.66x this session's baseline |
| compile + `optim.foreach` | T4 x1 | 77,763 | 18.1% | 3.70 GB | +0.1%: no gain |
| compile + chunked loss | T4 x1 | 74,884 | 17.4% | 2.70 GB | -1.0 GB for -3.6% speed |
| compile, `max-autotune-no-cudagraphs` | T4 x1 | 77,384 | 18.0% | 3.70 GB | no gain; first step 161 s vs 28 s |
| compile, `reduce-overhead` (CUDA graphs) | T4 x1 | failed | | | `RuntimeError: output of CUDAGraphs overwritten` (accumulation loop) |
| Baseline (eager), data parallel | T4 x2 | 86,293 | 10.0% | 7.00 GB | 1.84x of 1 GPU; all-reduce 2.6% |
| `torch.compile`, data parallel | T4 x2 | **148,586** | 17.3% | 3.70 GB | 1.91x of 1 GPU; all-reduce 4.6% |
| compile + foreach, data parallel | T4 x2 | 152,353 | 17.7% | 3.70 GB | +2.5%, inside the noise (opt share 2.2% vs 2.3%) |

**Reading the three sessions together.** `torch.compile` gave 83.4k, 89.8k and 77.7k tok/s in three Kaggle sessions
(1.77x, 1.87x, 1.66x of each session's own eager baseline); the same code differs by up to ~10% between sessions, so
only compare rows measured in the same session and quote ranges. On 2 x T4 with compile: 163.3k and 148.6k tok/s,
a 3.2-3.4x speed-up over the original single-GPU eager baseline (about 47k tok/s). One epoch (380M tokens) would take
39-43 minutes instead of 2.34 hours.

**Why foreach does not help.** The AdamW step makes about 23 passes over the 76 MB of fp32 parameters, gradients and
moments (read/write of p, g, m, v and the temporaries), roughly 1.7 GB of traffic, 5-7 ms on a T4's 320 GB/s. It is
limited by memory bandwidth, not kernel launches, so launching fewer kernels changes nothing. A fully fused kernel
could cut it to about 2 ms, which is under 1% of a compiled step. Not worth it; `optim.foreach` stays off.

**Memory flags are memory flags.** Chunked loss and activation checkpointing buy 1-3 GB at a 4-23% speed price. The
compiled model already fits in 3.7 GB, so neither is needed for the base config; they matter for bigger vocabularies,
models or the 6 GB GTX 1060. A bigger micro-batch never helps: compiled micro-batch 32 was 5% slower than 16.

Round 4 (fourth session): profile of the compiled step and the smaller micro-batch.
Baseline 46,867 tok/s, `torch.compile` 81,516 tok/s (18.9% MFU, **1.74x**), compiled micro-batch 8 x accum 8: 78,104 tok/s
(-4%, but only 2.03 GB). So micro-batch 16 is the sweet spot (8: -4%, 32: -5%).

Where the GPU time goes in the compiled step (`torch.profiler`, 3 steps, 2.6 s of GPU time; eager was 20% matmul):

| Share of GPU time | What |
|---|---|
| 45% | weight matmuls (`aten::mm`, Turing fp16 tensor-core GEMM kernels) |
| 24% + 6% | attention backward + forward (`fmha_cutlass*_sm75`, PyTorch's memory-efficient kernel) |
| 3% | fused log-softmax / cross-entropy (Triton, from compile) |
| ~22% | everything else: fused elementwise (norms, RoPE, SwiGLU, casts), optimizer, copies |
| CPU side | 41% of CPU time is "Command Buffer Full": the CPU is waiting for the GPU, so the GPU is still the bottleneck |

The weight matmuls run at about 18.7 TFLOPS (7.4 TFLOP of weight-matmul work per step in ~0.40 s), roughly 29% of the
65 TFLOPS marketing peak, which is about what a 70 W-capped T4 sustains. Attention takes 30% of the time for 12.5% of
the useful FLOPs (the causal mask halves the work the PaLM formula counts), so it is the least efficient part: a T4
(sm75) has no FlashAttention in PyTorch, so it gets the older CUTLASS kernel. That is the next ceiling, along with the
4.6% spent in the all-reduce.

**End to end on real data** (`ddp-smoke-t4x2` in the run log): same data, seed and config as the first run, now on 2 GPUs
with `torch.compile`. The loss is identical to 4 decimals through step 50, then differs by at most 0.03 per log interval
(normal run-to-run drift from fp16 rounding and a different micro-batch order across GPUs); validation bits-per-byte at
step 250 is 0.8212 against 0.8236. Throughput in the real training loop, loader included: **160.9k tok/s** over steps
20-250 (it drifts from 175k to 152k as the T4s heat up). One epoch would take about 39 minutes plus 30 s of compile.

Where the baseline step goes (wall time, synchronised phases): forward 32%, backward 67%, grad clip 0.2%,
optimizer 0.7%. Profiler (3 steps): matmul (`aten::mm`) is only ~20% of GPU time; elementwise `mul` ~20%,
dtype-cast copies ~16%, memory-efficient attention backward ~11%. The CPU spends 45% of its time waiting on a full
command queue ("Command Buffer Full"), i.e. the GPU is the bottleneck, not kernel launches.

## Ablation tables (Phases 6–7)

Fixed-token comparison at N tokens, plus fixed-time comparison at T minutes. ≥ 2 seeds where affordable.

| Variant | Params (total/active) | Val bpb @ N tok | Val bpb @ T min | Verdict |
|---|---|---|---|---|
| | | | | |
