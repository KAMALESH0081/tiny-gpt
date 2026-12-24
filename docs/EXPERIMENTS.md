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
| 2026-12-22 to 12-23 | **phase6-sweeps** | 114 runs in stages A-D (proxy 3.7M to 18.9M; see "Phase 6 sweeps" below); the 19M confirmation: Muon (spectral lr 0.007, fp16 Newton-Schulz) against AdamW (lr 2e-3), WSD 20%, 32,768 tok/step | Kaggle Tesla T4 x2, one run per GPU | 100M (19M runs), 25M-100M (proxy) | **0.5352** (Muon, 2 seeds) vs 0.5513 (AdamW) | 1.549 vs 1.596 | 78k / 70k (Muon, GPU 0 / 1), 80k / 72k (AdamW) | 6.54 hours of Kaggle session time in all; recipe in D-016; ablation table #1 below |
| 2026-12-23 | p7-moe-bench | d384 dense 18.88M against MoE 30.73M (18.93M active), Muon + fp16 Newton-Schulz, `torch.compile`, synthetic tokens | Kaggle Tesla T4 (1 GPU) | 32,768 tok/step x 20 | n/a | n/a | 89,983 dense / **57,893 MoE** (16 x 2 micro-batches) | MoE costs 1.55x per token (MFU 13.5% against 20.9% on active FLOPs; 5.2 against 3.7 GB); 2 GPU tests pass (fp16 and compile match the fp32 gradient to cosine 0.99999); 5.1 minutes of compute |
| 2026-12-23 | **p7a-moe-pilot** | MoE (16 routed, top 6, hidden 128 + shared 256), the D2 recipe (Muon 0.007 + AdamW 2e-3, WSD 20%, 32,768 tok/step), seeds 1337 and 1338 | Kaggle Tesla T4 x2, one run per GPU | 100M each (3,052 steps) | **0.5208 / 0.5214** (dense: 0.5352 / 0.5352) | 1.5072 / 1.5089 | 57.8k / 58.8k (dense 77.8k / 69.7k) | 0.0141 bpb better at equal tokens (4.7 std. errors), 1.2 to 1.55x slower per token; **not adopted for the main run** (D-017); 37.5 minutes of kernel time; 0 skipped fp16 steps |
| 2026-12-23 | tokenizer-mix16k | BPE, 16,384 vocab, 150 MB sample (50 MB TinyStories + 100 MB FineWeb-Edu, normalized and filtered) | laptop i3-N305 | n/a | n/a | n/a | n/a | train 61 s; held-out compression: web text 4.244 bytes/token against 3.509 for the TinyStories-only tokenizer (17.3% fewer tokens), stories 4.099 against 4.151 (+1.3% tokens); round trip exact |
| 2026-12-23 | data-mix16k | TinyStories (full) + FineWeb-Edu `sample/10BT/000_00000.parquet`, clean + exact dedup, new 16k tokenizer, mixed by `scripts/mix_shards.py` | laptop i3-N305, 2-3 workers | **1,177.0M train (385.1M stories 32.7% + 791.9M web 67.3%)** / 5.9M val | n/a | n/a | n/a | 1,799,240 + 723,851 documents kept (320,239 + 1,487 exact duplicates dropped); 4.121 / 4.219 / 4.187 bytes per token; web 533 s (6.3 MB/s), stories 304 s (5.2 MB/s); 2.3 GB, uploaded to Kaggle as a private dataset |
| 2026-12-23 | **main** | dense 18.88M (d384, 8 layers) on the mix (32.7% TinyStories + 67.3% FineWeb-Edu), Muon 0.008 + AdamW 2.5e-3, WSD (200 warmup, 20% decay), 65,536 tok/step, seed 1337, fp16 + compile + 2-GPU data parallel | Kaggle Tesla T4 x2 | **1,000.1M** (15,260 steps, 0.85 passes) | **stories 0.5329 / web 1.1620** (mix average 0.9562) | 2.775 (mix, computed); train 2.78 | 140.5k (session 1), 136.6k (session 2) | two kernel sessions, 2.31 h (3.03 of the 6 h cap with the bench and the pilot); 8 skipped fp16 steps; the logged `val_bpb` column of this run is stories-only, see "Phase 8"; checkpoint D:\tinygpt_data\runs\main\last.pt, snapshot at step 12,208 |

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

## Benchmarks (Phase 6): the proxy model and Muon

Kaggle session 5 (`tinygpt-bench`, 2 x T4 visible, torch 2.11 + cu130), synthetic tokens, 32,768 tokens per step,
20 timed steps after 5 warmup steps, `torch.compile` unless noted. Rows of one table come from one process each.

**GPU tests (`tests/test_gpu.py`): 6 passed in 52 s**, including the three new Muon ones. Newton-Schulz in fp16 vs fp32 on
the GPU: cosine 0.999995. Muon fast path (`foreach`) vs the plain loop: max abs difference 4.8e-8. Muon + fp16 autocast
+ `torch.compile` overfit test: loss 9.782 -> 1.845 with 0 skipped steps.

| Model (compiled unless noted) | Tok/s | ms/step | MFU | Peak mem | Notes |
|---|---|---|---|---|---|
| Proxy d128 (3.67M), micro-batch 32 | **229,103** | 143.0 | 12.2% | 4.37 GB | first step (compile) 30 s |
| Proxy d128, micro-batch 16 x accum 2 | 228,792 | 143.2 | 12.2% | 2.23 GB | same speed, half the memory |
| Proxy d128, eager | 104,522 | 313.5 | 5.6% | 9.30 GB | compile is 2.19x here |
| d256 (10.1M) | 108,204 | 302.8 | 14.3% | 5.67 GB | |
| d384 (18.9M, the base model) | 70,415 | 465.4 | 16.4% | 6.97 GB | micro-batch 32; 80k with micro-batch 16 in Phase 5 |

The proxy is not launch-bound (12% MFU, the same as the big model), so a 60M-token run takes about 4.4 minutes of GPU time
plus about 50 s of start-up (imports, 30 s of compile, evaluations).

| Optimizer, d128 | Tok/s | ms/step | Optimizer share of the step |
|---|---|---|---|
| AdamW (the Phase 5 implementation) | 215,184 | 152.3 | 6.4% |
| Muon, plain loop, fp32 Newton-Schulz | 177,798 | 184.3 | 24.4% |
| Muon, `foreach` fast path, fp32 | 197,385 | 166.0 | 4.9% |
| Muon, `foreach` fast path, fp16 | 195,072 | 168.0 | 4.1% |

**Reading it.** The plain-loop Muon spends a quarter of the step in the optimizer (hundreds of tiny matmuls, launch-bound);
batching equal-shaped matrices cuts that to 4.9%, below unfused AdamW's 6.4% (which launches hundreds of small kernels itself), so Muon's
own cost is not the story and fp16 Newton-Schulz adds nothing at this size. The tok/s column is less clean: the variants
differ by up to 10%, but the *same* baseline was measured at 229k and 215k within a minute, and the two baselines running at
the same time on the two GPUs gave 216k and 249k. T4 clocks drift by that much, so a difference below ~10% in this table is
not a result. The equal-time column of the ablation table therefore uses the tokens/s of the sweep runs themselves.
(The same stage at width 384 failed because of an argument-order mistake in the launcher script, fixed since; not repeated,
because the step there is 465 ms and Muon's ~8 ms optimizer phase cannot matter.)

**Two processes at once, one per GPU** (what a sweep does): 215,710 and 249,483 tok/s, against 215k-229k for one process
alone, so the Kaggle machine's CPU is enough for two runs at once and the sweep throughput is ~2x that of one run.

## Phase 6 sweeps (proxy models, Kaggle 2 x T4, one run per GPU)

All runs: TinyStories 16k shards, 50M training tokens (1,526 steps of 32,768 tokens), warmup 3M tokens, WSD with a 20%
linear decay to 0, weight decay 0.1, fp16 + loss scaling, `torch.compile`, validation = the whole validation set
(1.93M tokens), metric = validation bits-per-byte. Specs: `configs/sweeps/p6*.yaml`; raw results (not in git):
`D:\tinygpt_data\kaggle_out\<stage>\sweeps\`. Runs of one cell that differ only in the seed are averaged.

### Stage A: AdamW baseline, noise floor and learning rate x width (`p6a-adamw`)

Kaggle kernel `tinygpt-sweep` v1: 22 runs finished in 76.9 min (143 GPU-minutes), none failed or diverged. A run takes about 4.6 /
7.8 / 11.6 minutes at width 128 / 256 / 384 (start-up and compile included), at 241k / 133k / 88k tokens per second per GPU
while the other GPU is busy too.

| AdamW lr \ width (val bpb, 50M tokens) | 128 (3.67M) | 256 (10.1M) | 384 (18.9M) |
|---|---|---|---|
| 1e-3 | 0.7123 | 0.6311 | 0.6010 |
| 2e-3 | 0.6897 | **0.6193** | **0.5973** |
| 4e-3 | 0.6820 ±0.0035 (n=4) | 0.6234 | 0.5988 |
| 8e-3 | 0.6820 ±0.0025 (n=4) | 0.6661 | 0.6155 |
| 1.6e-2 | **0.6800** | 0.7221 | 0.6577 |
| 3.2e-2 | 0.7420 | not run | not run |

**The noise floor.** Four seeds of the width-128 run at lr 4e-3 gave 0.6774, 0.6813, 0.6847, 0.6848 and at lr 8e-3 gave 0.6805,
0.6797, 0.6852, 0.6826: both means 0.6820, standard deviations 0.0035 and 0.0025, **pooled sigma = 0.0030 bpb** (spread of
the eight runs 0.0078). A single run is therefore only good to about +-0.006 (2 sigma). Every comparison below is judged
against this; at width 128 the three rates 4e-3, 8e-3 and 1.6e-2 are indistinguishable (0.6820, 0.6820, 0.6800).

**Does the best AdamW learning rate transfer across width? No.** Reading the optimum between the grid points
(parabola in log2(lr) through the best point and its neighbours, `sweep_report.py --optimum`):

| Width | Best grid lr | Interpolated best lr | Val bpb at the best grid point |
|---|---|---|---|
| 128 | 1.6e-2 (a plateau from 4e-3 to 1.6e-2) | 1.2e-2 | 0.6800 |
| 256 | 2e-3 | 2.4e-3 | 0.6193 |
| 384 | 2e-3 | 2.3e-3 | 0.5973 |

The best rate drops about 5x between width 128 and 256 and then stays (fitted exponent -1.55 over the three widths, driven
by the first step; with a noise of 0.003 the 256-versus-384 difference is not resolved). Taking the width-128 rate to
width 384 costs +0.018 bpb at 8e-3 and +0.060 at 1.6e-2 (6 and 20 sigma); taking the width-384 rate down to width 128 costs +0.008 (about 2.6
sigma). This is the standard-parametrisation behaviour that muP is built to remove, and the reason every size needs its own sweep.
At the same 50M tokens the wider models are better: 0.680 -> 0.619 -> 0.597.

Five runs skipped 2-3 of their 1,526 fp16 steps (loss-scale overflow): width 128 at 1.6e-2 and 3.2e-2, width 256 at 4e-3 and
8e-3, width 384 at 4e-3. No run diverged.

### Stage B: Muon (`p6b-muon`)

Kernel `tinygpt-sweep` v2: 26 runs in 98.4 min, none failed, diverged or skipped a step. Hybrid optimizer: Muon (spectral
scale, `foreach` fast path, fp32 Newton-Schulz, momentum 0.95, Nesterov, 5 iterations) on the 56 block matrices, AdamW on
the tied embedding and the norm gains at `optim.lr` (stage A's best: 8e-3 / 2e-3 / 2e-3 for width 128 / 256 / 384).

| Muon lr (spectral) \ width (val bpb, 50M tokens) | 128 | 256 | 384 |
|---|---|---|---|
| 0.005 | 0.6562 | not run | not run |
| 0.01 | **0.6547** | **0.5965** | **0.5759** |
| 0.02 | 0.6598 ±0.0014 (n=3, see below) | 0.6061 | 0.5825 |
| 0.04 | 0.6685 ±0.0022 (n=3) | 0.6133 | 0.5926 |
| 0.08 | 0.6791 | 0.6276 | 0.6093 |
| 0.16 | 0.6940 | not run | 0.6367 |

**Muon beats AdamW at every width, at equal tokens, by far more than the noise (sigma 0.003):**

| Width | AdamW best (stage A) | Muon best | Difference | In sigma (single run vs the reference) |
|---|---|---|---|---|
| 128 | 0.6820 (mean of 8 seeds at two rates) | 0.6547 | -0.0273 (-4.0%) | -8.5 |
| 256 | 0.6193 | 0.5965 (rms 0.5955) | -0.0228 (-3.7%) | -5.4 |
| 384 | 0.5973 | 0.5759 | -0.0214 (-3.6%) | -5.1 |

Muon is ahead at every point of the validation curve, not only at the end: width 128 at steps 305 / 610 / 915 / 1220 / 1526 reads
0.830 / 0.755 / 0.729 / 0.713 / 0.655 for Muon against 0.936 / 0.809 / 0.770 / 0.745 / 0.681 for AdamW (width 384: 0.764 / 0.683 /
0.653 / 0.634 / 0.576 against 0.842 / 0.727 / 0.683 / 0.655 / 0.597).

**What it costs.** With the fp32 Newton-Schulz used here Muon's tokens per second, median over the runs of each width, is **0.97x /
0.87x / 0.83x** of AdamW's at width 128 / 256 / 384 (234k vs 242k, 117k vs 134k, 74k vs 89k tok/s). The iteration is
cubic in the width (115 GFLOP per step at 384, in fp32, which a T4 does without tensor cores), so the overhead is negligible
for the proxy and 20% for the 19M model. The fix is the fp16 Newton-Schulz that the GPU tests validated (cosine 0.999995 to fp32);
it is used from the next stage on (its speed: a cross-kernel estimate in stage C, and the same-kernel, same-GPU measurement in
stage D, which found 0.97x of AdamW at width 384). Equal-token comparisons are unaffected (the dtype does
not change the result), but at width 384 the equal-*time* gap is smaller than the equal-token gap until fp16 is on.

**The learning rate and width.** The best spectral rate at width 128 is 0.008 (parabola; the grid points 0.005 and 0.01 differ
by 0.0015, inside the noise). At widths 256 and 384 the best point of the grid is its *lowest* one (0.01), so the true optimum
is 0.01 or lower and the grid has to be extended downwards (done in the next stage). So far this is consistent with a rate that
does not move with width, against AdamW's 5x fall in stage A; it is not yet a verdict.
The two scale rules are one family: rms = spectral x 0.2 sqrt(fan_in) (2.3 at width 128, 3.2 at 256, 3.9 at 384), and the
measured optima map onto each other at width 128 (rms 0.004 <-> spectral 0.009). With the rms rule the best rate falls from
<= 0.004 (width 128) to <= 0.002 (256) because the rule contains a sqrt(width); the spectral rule has no such factor.
Best values: rms 0.6541 (128) and 0.5955 (256), equal to spectral within noise.

**The AdamW part barely matters.** At Muon lr 0.02 and 0.04 (width 128) the embedding/norm rate 4e-3 / 8e-3 / 1.6e-2 gives 0.6609 /
0.6603 / 0.6582 and 0.6710 / 0.6673 / 0.6671: differences of at most 0.004, about one sigma. 8e-3 stays.

### Stage C: width transfer, batch size, schedules, tricks (`p6c1`, `p6c2`, `p6c3`)

Kernel `tinygpt-sweep` v3: 53 runs in 131.4 min (230 GPU-minutes), none failed, diverged or skipped a step (p6c1 22 runs in
71.5 min, p6c2 11 runs in 8.7 min, p6c3 20 runs in 50.7 min). Recipe from stage B unless a run says otherwise: Muon (spectral
scale), muon lr 0.01, embedding/norm lr 8e-3 at width 128 and 2e-3 at 256 / 384, 32,768 tokens per step, 50M tokens, WSD with
a 20% linear decay. The width-256 and width-384 runs of this stage use the fp16 Newton-Schulz (`optim.muon_ns_dtype=fp16`).

**C0. The Muon learning rate does transfer across width.** Stage B's grid ended at its best point for widths 256 and 384, so
it was extended downwards (0.005, 0.0025). Spectral scale, val bpb at 50M tokens (stage B and C pooled; at width 128 only the
runs with the embedding rate at 8e-3):

| Muon lr \ width | 128 | 256 | 384 |
|---|---|---|---|
| 0.0025 | 0.6646 | 0.6042 | 0.5812 |
| 0.005 | 0.6562 | 0.5973 | **0.5744** |
| 0.01 | **0.6547** | **0.5965** | 0.5755 (fp32 0.5759, fp16 0.5752) |
| 0.02 | 0.6603 | 0.6061 | 0.5825 |
| 0.04 | 0.6673 | 0.6133 | 0.5926 |
| 0.08 | 0.6791 | 0.6276 | 0.6093 |
| 0.16 | 0.6940 | not run | 0.6367 |
| **interpolated best lr** | **0.0082** | **0.0075** | **0.0064** |

The best rate moves from 0.0082 to 0.0064 while the width triples (fitted exponent -0.23; AdamW in stage A: -1.55, a 5x fall),
and the three optima agree within what a grid of factor 2 and a noise of 0.003 can resolve (the curvature is about 0.004 bpb per
factor 2 on either side of the best point, so each optimum is good to roughly a factor 1.4). Taking the width-128 grid rate (0.01)
to width 384 costs +0.0011 bpb (0.3 sigma); AdamW's width-128 plateau (4e-3 to 1.6e-2) costs +0.0015, +0.018 or +0.060 there.
**One sweep at width 128 (4 minutes a run) therefore sets the Muon rate for the 19M model: about 0.007.** Caveat: only the
Muon rate transfers; the AdamW rate of the embedding/norm group was still set per width (stage B: it matters little, at most
0.004). fp16 Newton-Schulz costs no loss: width 384 at lr 0.01 gives 0.5752 against 0.5759 with fp32 (same seed).

**Speed with fp16 Newton-Schulz** (median tokens/s per run, T4; AdamW and fp32 Muon are from the stage A and B kernels, so
this is a cross-kernel comparison with the usual +-10% drift): width 256 134k AdamW, 117k fp32 Muon (0.87x), **126k fp16 Muon
(0.94x)**; width 384 89k, 74k (0.83x), **80k (0.90x)**. These ratios inherit the drift of the AdamW baseline (89k at width 384
in stage A, 80k and 72k on the two GPUs in stage D), so they are not the figure to use: stage D2 ran AdamW and fp16 Muon in
the same kernel on the same two GPUs and found **0.97x at width 384** (see D2).

**C1. Batch size at a fixed 50M tokens** (width 128, three learning rates per size around 0.01 x sqrt(batch / 32,768); 32k is
stage B's grid):

| Tokens per step | Steps | Best lr tried (parabola) | Val bpb at the best lr | vs 32k | tok/s |
|---|---|---|---|---|---|
| 16,384 | 3,052 | 0.0071 (0.0066) | 0.6595 | +0.0048 (1.1 sigma) | 222k |
| **32,768** | 1,526 | 0.01 (0.0082) | **0.6547** | | 238k |
| 65,536 | 763 | 0.0141 (0.0104) | 0.6639 | +0.0092 (2.2 sigma) | 242k |
| 131,072 | 381 | 0.01, the lowest tried | 0.6889 | +0.0342 (8 sigma) | 247k |
| 262,144 | 191 | 0.0141, the lowest tried | 0.7690 | +0.1143 (27 sigma) | 219k |

(sigma of a difference of two single runs = 0.0030 x sqrt 2 = 0.0042.) **At this budget the loss stops improving, then degrades,
once the batch passes 32k tokens: the critical batch size of this model at 50M tokens is between 32k and 64k.** Below it a smaller
batch costs only a little (16k is within noise but 7% slower in tokens/s); above it the same tokens in fewer steps cost real loss.
Throughput is flat from 16k to 262k tokens per step (219k to 247k), so on one T4 a bigger batch buys no speed. The best Muon
rate rises only weakly with the batch (0.0066 / 0.0082 / 0.0104, about batch^0.33, against the sqrt rule's 0.5); at 128k and 256k
the lowest rate tried won, so those two optima are not bracketed (a parabola through the three points puts the 128k optimum near
0.003 and gains about 0.005, nowhere near the 0.034 gap). The critical batch size grows as the loss falls
(McCandlish et al. 2018), so the base model's 65,536 tokens per step at 380M tokens is not contradicted by this 50M-token result,
but it is also not confirmed by it; the proxy recipe stays at 32,768.

**C2. WSD against cosine, and the decay.** One constant-learning-rate run (`stable`, 2,432 steps = 79.7M tokens, snapshots at
608 / 912 / 1,216 / 1,368 / 2,432) and a decay branched off it for every budget, against cosine runs from scratch (val bpb):

| Budget | cosine from scratch | WSD linear | WSD sqrt | WSD cosine |
|---|---|---|---|---|
| 760 steps (24.9M tokens) | 0.7060 | 0.6976 | **0.6959** | 0.7007 |
| 1,520 steps (49.8M) | 0.6555 | 0.6542 | **0.6519** | 0.6564 |
| 3,040 steps (99.6M) | **0.6221** | 0.6253 | 0.6225 | 0.6267 |

All decays cover the last 20% and end at 0. **WSD matches cosine** (within 0.005 at 50M and 100M tokens, 0.005 to 0.010 better
at 25M) **while one constant-LR run serves every budget**: for three budgets the WSD branches cost 80M + 35M = 115M tokens of
training against 175M for the three cosine runs, and each further budget costs only its decay. What the decay buys is large:
the constant-LR run stands at 0.7554 / 0.7129 / 0.6997 / 0.6899 at steps 608 / 1,216 / 1,824 / 2,432, the decayed branches end
0.055 to 0.067 below the snapshot they start from. The branch is the same run as a straight one: `wsd-b1520-linear` 0.6542
against 0.6547 (stage B) and 0.6544 / 0.6537 / 0.6577 (three seeds, p6c3) for the straight-through run.
**Shape:** sqrt (1 - sqrt(progress)) <= linear <= cosine at all three budgets, by 0.002 to 0.003 per rung. The branches of a
budget share their constant-LR prefix and their data order, so this ordering is less noisy than seed-to-seed (0.003), but it
is one seed and a small effect: sqrt is a free marginal gain, not a finding to build on. **Length** (linear, 1,520 steps):
decay over 10% / 20% / 40% of the run gives 0.6626 / 0.6542 / 0.6492, so on a short run a longer decay still helps (0.4 against
0.2: -0.0050, 1.2 sigma; 0.1 against 0.2: +0.0084, 2.0 sigma); the WSD literature suggests 10-20% suffices at long horizons.

**C3. The small-model tricks: none helps.** Width 128, 3 seeds each (1337 / 1338 / 1339), Muon baseline sigma = 0.0021 (the
pooled stage A figure is 0.0030). A difference counts beyond 2 standard errors, i.e. 0.0034 with three seeds on each side:

| Variant | Params | Val bpb (3 seeds) | vs baseline | In std. errors | tok/s | Verdict |
|---|---|---|---|---|---|---|
| baseline (Muon, tied, SwiGLU) | 3.67M | 0.6552 +-0.0021 | | | 239k | |
| z-loss 1e-4 | 3.67M | 0.6548 +-0.0020 | -0.0004 | -0.3 | 234k | no effect |
| logit soft-cap 30 | 3.67M | 0.6545 +-0.0022 | -0.0007 | -0.4 | 202k | no effect, 15% slower |
| ReLU^2 (ffn 576, same params) | 3.67M | 0.6537 +-0.0023 | -0.0015 | -0.9 | 238k | no effect |
| untied head, normal init | 5.77M | 0.6571 +-0.0021 | +0.0018 | +1.1 | 232k | no effect |
| untied head, zero init | 5.77M | 0.6533 +-0.0004 | -0.0020 | -1.1 | 239k | no effect (+2.1M params) |
| ReLU^2 at muon lr 0.005 / 0.02 (1 seed) | 3.67M | 0.6582 / 0.6575 | | | | the best rate does not move |

No trick moves the loss by more than 1.2 standard errors; the best two means (zero-init head, ReLU^2) are 0.002 below the
baseline, which three seeds cannot tell from noise and which is smaller than the 0.003 a single run wobbles by. Resolving 0.002 would
take about ten seeds of each; not worth the GPU hours. These are stability measures (logit capping and z-loss bound the logit
growth that destabilises large or low-precision runs, a zero-init readout is muP's rule), and this setting (QK-norm, tied
embeddings, loss-scaled fp16, Muon, 50M tokens) never needed them. The soft-cap's 15% slowdown is an extra elementwise pass
(forward and backward) over the 32,768 x 16,384 logits; it was not profiled. Nothing is adopted.

**What stage C settles for the recipe:** Muon rate about 0.007 at any width; 32k tokens per step at this budget; WSD with a decay
of at least 20% (sqrt shape marginally ahead); none of the five tricks. Stage D (next) confirms it on the 19M model and compares
tokenizers.

### Stage D: the 19M confirmation and the tokenizer size (`p6d2-confirm`, `p6d1-tokenizer`)

Kernel `tinygpt-sweep` v4: 13 runs in 85.5 min (158 GPU-minutes; p6d2 4 runs in 54.6 min, p6d1 9 runs in 30.2 min), none failed,
diverged or skipped a step, and the 32k-vocabulary runs fitted in memory (micro-batch 16 x 2 accumulation steps). The four
stages used 392 kernel minutes in all: **6.54 h** of the 7 h that were approved.

**D2. Does the proxy's recipe hold on the 19M model?** d384 (18.88M parameters), **100M tokens** (3,052 steps of 32,768 tokens,
twice the budget of the sweeps), 20% linear decay, warmup 92 steps. Muon takes the rate found on the width-128 proxy, **0.007**,
untouched (spectral scale, fp16 Newton-Schulz, 2e-3 for the embedding and norm gains); AdamW takes its stage A optimum, 2e-3.
Neither was re-tuned for 100M tokens. Each optimizer ran once on each GPU, so the pairs on one GPU are comparable (GPU 1 was
about 10% slower than GPU 0 for both optimizers).

| Run | GPU | Tokens | Val bpb | ms per step | Steady tok/s | Training time |
|---|---|---|---|---|---|---|
| Muon, seed 1337 | 0 | 100.0M | **0.5352** | 421 | 77.8k | 21.4 min |
| Muon, seed 1338 | 1 | 100.0M | **0.5352** | 470 | 69.7k | 23.9 min |
| AdamW | 0 | 100.0M | 0.5513 | 410 | 79.9k | 20.8 min |
| AdamW, 11% more tokens | 1 | 111.4M | 0.5454 | 456 | 71.8k | 25.8 min |

(Training time = tokens / steady tokens per second, without the compile and the five evaluations. Standard errors below use
sigma = 0.003 for a difference between the mean of two Muon runs and one AdamW run: 0.0037.)

- **Equal tokens: Muon is 0.0161 bpb better (-2.9%, 4.4 standard errors).** The two seeds agree to four decimals at the end,
  though their curves differ by up to 0.0017 before the decay; two runs cannot estimate the noise, so 0.003 stays the yardstick.
- **Equal time: Muon is still ahead.** AdamW with 11% more tokens is 0.0102 worse (2.8 standard errors) although it trained 8%
  *longer* than Muon on the same GPU (25.8 against 23.9 min). Taking AdamW's two points (0.038 bpb per doubling of tokens; the
  proxy's slope was 0.036) to exactly Muon's time, which buys AdamW 2.8% more tokens, gives 0.5497: **0.0145 better (4.0
  standard errors)**.
- **Speed: fp16 Muon runs at 0.97x of AdamW** at width 384 (0.973 on GPU 0, 0.970 on GPU 1), a 3% cost. The cross-kernel 0.90x
  of stage C was mostly clock drift.
- **Token efficiency:** AdamW needs about **134M tokens (1.34x) to reach the loss Muon has at 100M**. At 50M tokens (width 384,
  stages A and B: 0.5973 against 0.5759, a gap of 0.0214) the same arithmetic gives 1.5x. The advantage is real and shrinks as
  the token budget grows.
- **Where the gap lives.** Gap in val bpb (Muon mean minus AdamW) at 20 / 40 / 60 / 80 / 100% of the run: -0.048 / -0.027 /
  -0.017 / -0.009 / **-0.016**. At the constant rate AdamW catches up, and the final decay is worth more to Muon (0.0605 bpb
  between step 2,440 and the end) than to AdamW (0.0530), which opens the gap again. Muon reaches AdamW's loss in 1.25 to 1.36x
  fewer steps.

**D1. Tokenizer size.** BPE vocabularies of 8,192 / 16,384 / 32,768 tokens, each trained on TinyStories only, validated on the
same documents (the split is by document hash). Width 128, 250 MB of training text for each (60.3M / 59.9M / 59.8M tokens,
1,841 / 1,827 / 1,824 steps), three Muon rates each, micro-batch 16 x 2, otherwise the proxy recipe. Val bpb, one run per cell:

| Vocab | Params (embedding share) | Bytes per token | Muon lr 0.0035 | 0.007 | 0.014 | Tokens/s | Text MB/s |
|---|---|---|---|---|---|---|---|
| 8,192 | 2.62M (40%) | 4.144 | 0.6514 | **0.6466** | 0.6501 | 282k | 1.17 |
| 16,384 | 3.67M (57%) | 4.175 | 0.6510 | **0.6464** | 0.6473 | 214k | 0.89 |
| 32,768 | 5.77M (73%) | 4.182 | 0.6493 | 0.6466 | **0.6451** | 174k | 0.73 |

(Tokens/s is the median of the three runs of a row; text MB/s = tokens/s x bytes per token.)

- **The three vocabularies tie in bits-per-byte.** At the common rate 0.007 they differ by 0.0002; at the best rate of each by at
  most 0.0015, against a standard error of 0.0042 for the difference of two single runs (and taking the best of three rates
  flatters each minimum a little). The 8k and 16k curves are bracketed at 0.007 (parabola optima 0.0074 and 0.0089); the 32k
  one was still falling at the largest rate, 0.014, the edge of the grid.
- **Small vocabularies start slower and catch up.** At 20% of the run the loss is 0.8106 (8k) / 0.8027 (16k) / 0.8023 (32k), at
  80% 0.7040 / 0.7033 / 0.7027, and after the decay 0.6466 / 0.6465 / 0.6467 (the lr 0.007 runs).
- **What differs is cost.** The embedding and softmax matrix is 40% / 57% / 73% of the proxy's parameters, and the throughput
  falls from 1.17 MB of text per second (8k) to 0.89 (16k) and 0.73 (32k): 32k is 19% slower than 16k for no measurable gain, 8k
  is 31% faster. On the 19M model the embedding is a third of the parameters, so the gaps will be smaller (not measured).
- **Scope.** TinyStories has a small vocabulary and repetitive text (all three tokenizers compress it to about 4.2 bytes per
  token), which is why the size does not matter here. FineWeb-Edu, the other part of the Phase 8 mix, has a long tail of rare
  words that a bigger vocabulary may serve better; this table says nothing about that.

**What stage D settles.** (1) The recipe tuned on the 3.7M proxy carries over to the 18.9M model without re-tuning: Muon beats
AdamW by 0.016 bpb at 100M tokens and by 0.010 to 0.015 at equal wall-clock, for 3% of the throughput. (2) The gain is a
token-efficiency factor of 1.3 to 1.5x that shrinks as the budget grows (1.5x at 50M tokens, 1.3x at 100M); whether it survives
Phase 8's 0.5 to 1B tokens is not known. (3) On TinyStories the vocabulary size is a question of speed, not of quality.

## Phase 7: the mixture-of-experts layer (Kaggle T4)

Phase 7 was cut to one architecture, DeepSeekMoE-style (D-017): 1 shared expert (hidden width 256) and 16 routed experts
(hidden width 128) of which the top 6 run per token, so the active hidden width is 256 + 6 x 128 = 1,024, the width of the dense
SwiGLU it replaces. d384, 8 layers: **30.73M parameters in total, 18.93M active per token** (dense: 18.88M; the extra 0.05M is
the router). MLA, MTP and sliding-window attention were not built (study note in docs/learning/07-moe-and-the-architectures-we-skipped.md).

### Does it run on a T4, and what does it cost? (kernel `tinygpt-bench` v6, 5.1 minutes of compute)

**GPU tests** (`tests/test_gpu.py -k moe`, 2 passed, 70.8 s): the d384 MoE model with fp16 autocast, eager and `torch.compile`d,
on one batch of 32 x 1,024 tokens. Loss 9.77921 in both modes; the gradient of each has cosine **0.999993** to the fp32 gradient,
and eager against compiled 0.999996. At initialization 19,193 of the 393,216 expert assignments (4.9%) overflow the capacity in
fp32, 19,173 in fp16 eager and 19,184 compiled (a few tokens next to a routing tie go the other way), and the busiest expert
takes 2.07x its fair share, as it should before the load-balancing bias has done anything. A 15-step run with Muon (fp16
Newton-Schulz), fp16 and compile overfits one batch: loss 9.779 -> 2.954.

**Speed** (one T4, compiled, Muon + fp16 Newton-Schulz, synthetic tokens, 32,768 tokens per step, 20 timed steps after 5 warm-up
steps; `scripts/bench.py`). MFU counts the *active* parameters' FLOPs (counting the idle experts would flatter the MoE).

| Model | Micro-batch | Tokens/s | ms per step | MFU | Memory | Forward / backward / optimizer |
|---|---|---|---|---|---|---|
| Dense 18.88M | 32 x 1 | 93,102 | 352.0 | 21.6% | 6.92 GB | 28.9 / 65.1 / 5.5% |
| Dense 18.88M | 16 x 2 | 89,983 | 364.2 | 20.9% | 3.65 GB | 28.5 / 65.7 / 5.4% |
| **MoE 30.73M (18.93M active)** | 16 x 2 | **57,893** | 566.0 | 13.5% | 5.23 GB | 35.3 / 58.2 / 5.8% |
| MoE 30.73M (18.93M active) | 32 x 1 | 56,791 | 577.0 | 13.2% | 9.89 GB | 34.5 / 59.0 / 5.7% |

- **The MoE costs 1.55x per token** (89,983 / 57,893 at the same micro-batch) for the same *active* parameters. The forward pass
  is where it shows (35% of the step against 29%): the dispatch is gathers and scatters into padded `(experts, capacity, d)`
  buffers, which are memory-bound, and each expert's matrices are only 384 x 128, too small to keep a tensor core busy. The
  padding itself adds 25% matmul work (capacity factor 1.25). The optimizer share is the same 5.5%: Muon treats each expert's
  matrix as one more matrix.
- **The break-even for the pilot follows from that.** With the equal-time slope of Phase 6 (0.036 to 0.038 bpb per doubling of
  tokens) a dense model that is allowed the MoE's training time sees 1.55x the tokens, worth log2(1.55) x 0.037 = **0.023 bpb**.
  Adding the noise of one comparison (about 0.006 for the mean of two seeds against two seeds) gives the decision rule used in
  the pilot: the MoE must reach about **0.505 or better at 100M tokens**, against the dense models' 0.5352.
- Memory is not a problem at micro-batch 16 x 2 (5.2 GB of the T4's 15 GB), so the pilot uses 16 x 2. The first compiled
  step took 66.6 s for the MoE against 36.0 s for the dense model (both at 16 x 2).

### The pilot: does it beat the dense model? (`p7a-moe-pilot`, kernel `tinygpt-sweep` v5, 37.5 minutes)

Two MoE runs on the stage D2 recipe, so the dense Muon runs of D2 are the reference: d384, **100M tokens** (3,052 steps of 32,768
tokens, warmup 92), WSD with a 20% linear decay, Muon 0.007 with fp16 Newton-Schulz and AdamW 2e-3 for the embedding and the norm
gains, micro-batch 16 x 2. The router is on AdamW, the capacity factor 1.25, the balancing step 0.001; nothing else was tuned.
One run per GPU, as in D2. None of the four runs skipped a step or diverged. Kernel time 37.5 minutes (the budget was under an hour).

| Run | GPU | Val bpb | Steady tok/s | Whole run (with compile and 5 evaluations) |
|---|---|---|---|---|
| **MoE**, seed 1337 | 0 | **0.5208** | 57,778 | 36.1 min |
| **MoE**, seed 1338 | 1 | **0.5214** | 58,813 | 35.6 min |
| Dense Muon, seed 1337 (D2) | 0 | 0.5352 | 77,824 | 23.4 min |
| Dense Muon, seed 1338 (D2) | 1 | 0.5352 | 69,657 | 25.6 min |

Val bpb of the mean of the two seeds along the run (steps 610 / 1,220 / 1,830 / 2,440 / 3,050, the last after the decay):

| | 610 | 1,220 | 1,830 | 2,440 | 3,050 |
|---|---|---|---|---|---|
| Dense | 0.6790 | 0.6280 | 0.6066 | 0.5956 | 0.5352 |
| MoE | 0.6683 | 0.6151 | 0.5934 | 0.5815 | 0.5211 |
| Difference | -0.0107 | -0.0130 | -0.0131 | -0.0141 | **-0.0141** |

- **Equal tokens: the MoE is better by 0.0141 bpb (-2.6%).** With sigma = 0.003 per run, the standard error of two means of two is
  0.003: **4.7 standard errors**, and the two seeds agree within 0.0006. The gap opens early (-0.011 at 20% of the run) and stays
  between -0.013 and -0.014 from 40% on; it does not grow with the tokens inside 100M.
- **Equal time: not better by enough.** The dense model that is given the MoE's training time sees as many times more tokens as it is
  faster, and each doubling is worth 0.037 bpb (stage D2's slope). The speed ratio is not one number, so all of them are shown:

| Dense tok/s / MoE tok/s | Source | Dense's gain from the extra tokens | MoE's net advantage | Bar to adopt (0.006) |
|---|---|---|---|---|
| 1.18 | pilot, GPU 1 | 0.0090 | +0.0051 | not reached |
| 1.27 | pilot, mean of both GPUs | 0.0125 | +0.0016 | not reached |
| 1.35 | pilot, GPU 0 | 0.0159 | -0.0018 | not reached |
| 1.55 | bench, one T4, synthetic tokens | 0.0235 | -0.0094 | not reached |

  **The rule fixed before the pilot** (D-017: adopt only if the MoE beats dense by more than the noise, about 0.006, *after* its
  slowdown) **is not met under any of the four ratios**; at the best one the margin is +0.0051, at the worst the MoE is behind. The
  MoE's speed matched its bench (57.8k and 58.8k against 57.9k) while the dense runs were 14 to 23% slower than in the bench (77.8k
  and 69.7k against 90.0k); the cause was not investigated (two training processes shared the VM's CPU cores, and the MoE's longer GPU
  steps would hide that), which is why the ratio is shown four ways. For the main run (two T4s, data parallel, one process pair)
  the true ratio is between the pilot's and the bench's.
- **The load balancer works.** The first logging interval (steps 1-20) dropped 18.5% / 19.9% of the assignments, with the busiest expert at
  2.4x / 2.55x its fair share (bias 0, router at its initialization). By step 100 the drop was 2.3% / 2.5%, by step 300 0.2% / 0.3%; over
  steps 300-3,052 it averaged 0.19% / 0.23%, and in the last tenth of the run 0.06% / 0.04% with the busiest expert at 1.10x (1.02x / 1.03x
  at the end). Through the stable phase the busiest expert wandered between 1.1x and 1.7x. So the capacity of 1.25 cost almost nothing
  after the first minute, and no routing collapse happened.

**What stays open (said plainly).** (1) One comparison: two seeds, one budget (100M tokens), TinyStories only; the pilot says nothing about
10x the tokens or about web text, where the extra 12M parameters might hold more facts. (2) Nothing of the MoE was tuned (expert count and
width, top-k, shared width, capacity, bias step, router optimizer); the dense recipe was tuned for 114 runs. (3) The MoE's 1.2 to 1.55x
cost is an implementation property, not a law: a dispatch that casts to fp16 before the scatter or fewer, larger experts could shrink it, and a
1.2x MoE would clear the bar. (4) The MoE is rejected *for the main run*, not for good: the layer, its tests and its flag stay in the library.

## Phase 8: the main pre-training run (Kaggle 2 x T4)

The dense 18.88M model of Phase 3 (the MoE was not adopted, D-017) on the TinyStories + FineWeb-Edu mix of D-018: **15,260 steps of 65,536
tokens = 1,000,079,360 tokens**, 0.85 passes over the 1,177M-token mix, Muon 0.008 on the hidden matrices and AdamW 2.5e-3 on the embedding
and norm gains, WSD with 200 warmup steps and a linear decay over the last 20% (steps 12,208 to 15,260), weight decay 0.1, fp16 with loss
scaling, `torch.compile`, own 2-GPU data parallel, seed 1337. Nothing was tuned on the mix. The figure is `scripts/plot_run.py` on the run's `metrics.csv`.

![Main run: training loss and validation bits per byte](img/phase8-main-run.png)

| Session | Kernel | Steps | Tokens | Training time | Kernel time | Tokens/s (average) | Skipped fp16 steps |
|---|---|---|---|---|---|---|---|
| 1, the 20-minute check | `tinygpt-train` v5 | 1 to 2,289 | 150.0M | 1,171 s | 0.38 h | 140.5k | 0 |
| 2, the rest | `tinygpt-train` v6 | 2,290 to 15,260 | 850.1M | 6,792 s | 1.93 h | 136.6k | 8 |
| **Total** | | 15,260 | **1,000.1M** | 7,963 s (2.21 h) | **2.31 h** | 125.6k over everything | 8 |

With the benchmark (0.09 h) and the MoE pilot (0.63 h) the Kaggle total of this phase is **3.03 of the 6 h** that were approved. Session 2
resumed from session 1's `last.pt` (step 2,289) and went on to the end; `metrics.csv` has no repeated or missing step.

### Validation bits per byte on each source (the last column is computed, not logged)

Each source has its own fixed validation set (documents chosen by hash, never trained on); 100 micro-batches of 16 x 1,024 tokens per
evaluation, the same windows every time. The mix average weighs the two by the bytes of their full validation sets (32.7% stories, 67.3% web).

| Step | Tokens | TinyStories | FineWeb-Edu | Mix average |
|---|---|---|---|---|
| 1,000 | 65.5M | 0.6942 | 1.3819 | 1.1569 |
| 2,000 | 131.1M | 0.6533 | 1.3289 | 1.1079 |
| 3,000 | 196.6M | 0.6382 | 1.3055 | 1.0872 |
| 4,000 | 262.1M | 0.6292 | 1.2955 | 1.0775 |
| 5,000 | 327.7M | 0.6274 | 1.2863 | 1.0708 |
| 6,000 | 393.2M | 0.6218 | 1.2797 | 1.0645 |
| 7,000 | 458.8M | 0.6190 | 1.2756 | 1.0608 |
| 8,000 | 524.3M | 0.6166 | 1.2724 | 1.0579 |
| 9,000 | 589.8M | 0.6144 | 1.2707 | 1.0560 |
| 10,000 | 655.4M | 0.6151 | 1.2667 | 1.0536 |
| 11,000 | 720.9M | 0.6103 | 1.2660 | 1.0515 |
| 12,000 | 786.4M | 0.6107 | 1.2639 | 1.0502 |
| 13,000 | 852.0M | 0.5931 | 1.2410 | 1.0290 |
| 14,000 | 917.5M | 0.5683 | 1.2074 | 0.9983 |
| 15,000 | 983.0M | 0.5377 | 1.1684 | 0.9621 |
| **15,260 (end)** | **1,000.1M** | **0.5329** | **1.1620** | **0.9562** |

The mix average at the end is 2.775 nats per token on the validation mix (the bits per byte times ln 2 times the validation set's 4.187
bytes per token), and the training loss averaged over the last ten logs is 2.78: **train and validation agree, there is no overfitting
at 0.85 passes.** The last logged training value, 2.74, is a 10-step window (the run ends 10 steps after a log), so the figure's end label
is lower than that average.

- **Plateau then decay, as in Phase 6.** From step 4,000 to 12,000 (524M tokens at the peak rate) the stories gained 0.0185 and the web text
  0.0316. The decay then took **0.0778 off the stories (-12.7%) and 0.1019 off the web text (-8.1%)** from the evaluation at step 12,000 to the end,
  in 3,260 steps (214M tokens), 3 to 4 times what the plateau gave, and both curves were still falling when the rate reached zero.
- **Stability.** No divergence. Gradient norm 4.5 at step 50 (warmup), below 1.4 from step 100, between 0.31 and 0.59 after step 500. The
  loss scale rose from 65,536 to 2,097,152 and backed off 8 times (log windows ending at steps 5,250, 6,700, 7,700, 8,750, 10,350, 11,400,
  11,800, 14,450), each costing one skipped step: 0.05% of the steps, none in session 1.
- **Throughput.** The first intervals after the resume ran at 166k tokens/s (in line with Phase 5's 149k to 175k), fell to 131k to 139k within
  300 steps, and then held between 135k and 138k (10th to 90th percentile of the logged intervals: 134.7k to 137.7k) for the remaining 12,600
  steps. That shape looks like the T4s throttling as they heat up; clocks and temperatures were not logged, so it is a guess. **MFU 15.9%**
  (151 MFLOP per token, 65 TFLOPS per T4, two T4s), 76% of two times the 90.0k tokens/s that one T4 gave in the Phase 7 bench for the same
  model and micro-batch. Where the other 24% goes (the gradient all-reduce over PCIe, real data loading against synthetic tokens, the
  throttling) was not measured.
- **What the model does.** Samples with fixed seeds (docs/learning/08-main-pretraining-run.md): the stories are coherent and well formed;
  the web text is grammatical and on topic in register but mostly wrong ("the water cycle has a magnetic field"). The snapshot at the
  start of the decay (step 12,208) drifts further off topic on the same prompts and seed.
- **The cost of sharing the model.** The stories-only run of Phase 4 reached **0.486** on these same validation documents with 380M story
  tokens and AdamW (run log at the top, `base-tinystories`). The mix reaches 0.533 with 327M story tokens and the better optimizer. So the web text
  seems to cost the stories about 0.05 bits per byte (10%) at this model size, i.e. the model is capacity-bound, not data-bound. This
  compares two recipes and one seed each; a stories-only control with the Phase 6 recipe would settle it and was not run.

### How to read this run's `metrics.csv` (a mistake found after the run)

The `val_loss` and `val_bpb` columns of this run, and `final_val_bpb`, `best_val_bpb` and `val_curve` in its `result.json`, are **not** the mix's.
The trainer then evaluated the union validation set as a third set; the set is read front to back and the stories' file comes first, so
its 1.6M tokens were all TinyStories, and the bits per byte divided by the mix's 4.187 bytes per token instead of the stories' 4.121. They
are the stories' number times 0.98422 at every evaluation (final: 0.5245 against 0.5329), which is also why they were lower than both sources.
Use `val_bpb_tinystories` and `val_bpb_fineweb_edu` (valid, unaffected), or the mix average `0.3271 x stories + 0.6729 x web`. The trainer is
fixed (D-018, Correction) and its test fails on the old code.

## Phase 9: supervised fine-tuning on chat and tool calls (Kaggle 2 x T4)

The Phase 8 base model (18.88M, step 15,260) fine-tuned on `sft16k` (D-019): 8,717 packed rows of 1,025 slots, 37,112 conversations,
8.75M real tokens (**97.9% of the slots**; one conversation per row would fill 23.0%), 4.51M trained targets, 3.242 bytes per trained token.
Loss on the assistant's turns only (D-020), token-weighted accumulation (D-021), cosine decay to 10% with 30 warmup steps, 16 rows per step,
fp16, `torch.compile` (the one packed-row GPU test passed on the T4 first, so the compiled path ran), seed 1337, same data order in every run.
Muon peak rate and AdamW rate at the pre-training ratio of 3.2. Each run is a complete SFT run on one T4; two ran at the same time.

### Before: the base model (first 20 dialogues of each set, on the laptop's CPU)
| Set | Bits per byte of the assistant text | Valid tool calls | Right arguments |
|---|---|---|---|
| tools (in-distribution) | 2.582 | 0 of 37 | 0 |
| held-out | 2.563 | 0 of 29 | 0 |
| stories | 0.611 | | |
| chat | 1.266 | | |

Twenty dialogues, not the whole sets, because the base model fails every call and each failed turn must be generated (6 minutes on the CPU):
the stories and chat numbers are not exactly comparable with the "after" columns, which use every dialogue.

### After: six runs, the whole evaluation sets (500 held-out and 445 in-distribution dialogues, 300 stories, 119 chat)
| Sweep | Muon peak | Epochs | Minutes | Tokens/s | Bits per byte: tools | held-out | stories | chat |
|---|---|---|---|---|---|---|---|---|
| p9 | 0.0015 | 3 | 7.7 | 67.3k | 0.013 | 0.053 | 0.485 | 0.711 |
| p9 | 0.003 | 3 | 8.2 | 62.0k | 0.013 | 0.058 | 0.511 | 0.771 |
| p9 | 0.006 | 3 | 7.1 | 67.3k | 0.013 | 0.066 | 0.533 | 0.836 |
| p9 | 0.012 | 3 | 7.7 | 62.1k | 0.013 | 0.071 | 0.561 | 0.912 |
| p9b | 0.00075 | 2 | 5.7 | 62.2k | 0.013 | 0.058 | **0.439** | **0.657** |
| **p9b (chosen)** | **0.0015** | **2** | 5.7 | 62.0k | 0.013 | **0.050** | 0.453 | 0.672 |

Tool behaviour of every run (turn by turn on gold histories, greedy decoding; D-022). The first block is the in-distribution set, the second
the held-out one (phrasings, names and facts that training never uses).
| Run (Muon, epochs) | Calls: valid | right arguments | same result | exact | Answers report the result | Replies: no call | Dialogues exact |
|---|---|---|---|---|---|---|---|
| 0.0015, 3 | 100% | 99.2% | 99.5% | 99.0% | 100% | 100% | 28.8% |
| 0.003, 3 | 100% | 99.4% | 99.5% | 99.1% | 99.9% | 100% | 31.9% |
| 0.006, 3 | 100% | 99.4% | 99.4% | 99.1% | 99.9% | 100% | 29.9% |
| 0.012, 3 | 100% | 99.5% | 99.6% | 99.2% | 99.7% | 100% | 28.1% |
| 0.00075, 2 | 100% | 99.1% | 99.1% | 98.8% | 100% | 100% | 27.4% |
| **0.0015, 2** | 100% | 99.0% | 99.2% | 98.7% | 100% | 100% | 27.9% |

| Run (Muon, epochs), held-out | Calls: decided to call | valid | right arguments | same result | exact | Answers report the result | Replies: no call | Dialogues exact |
|---|---|---|---|---|---|---|---|---|
| 0.0015, 3 | 77.3% | 75.5% | 67.1% | 67.9% | 67.0% | 97.7% | 59.4% | 13.2% |
| 0.003, 3 | 76.3% | 75.3% | 67.1% | 67.7% | 67.0% | 96.6% | 80.2% | 15.6% |
| 0.006, 3 | 75.3% | 74.7% | 64.9% | 65.4% | 64.8% | 96.4% | 68.1% | 15.0% |
| 0.012, 3 | 73.7% | 72.3% | 64.2% | 64.9% | 64.1% | 96.1% | 65.7% | 15.6% |
| 0.00075, 2 | 76.0% | 74.7% | 64.1% | 65.2% | 64.0% | 99.7% | 81.2% | 15.2% |
| **0.0015, 2** | 76.2% | 74.9% | 66.6% | 67.6% | 66.5% | 99.1% | 77.8% | 14.8% |

The held-out set has 772 call turns, 746 answer turns and 207 reply turns. "Valid" = parses, known tool, right argument names; "right
arguments" and "same result" are checked by running the tool, so equivalent spellings count. "Exact" is the gold turn character for
character; for a free-text answer, exact is low even when the answer is right (about 39% to 47%), which is why "reports the result" is
the answer metric.

### What the numbers say
- **The base model could not do any of it, and every run can**: 0% valid calls before, 99% to 100% on seen wordings and 72% to 76% on unseen
  ones after. Across the six runs the held-out valid-call rate spans 72.3% to 75.5% (558 to 583 of 772 calls); the standard error of one
  percentage on 772 calls is about 1.7 points, so only the highest-rate run (0.012) is plausibly worse, and the rest are not separable.
- **The learning rate shows in the language skills, not in the tool skills.** Stories bits per byte go from 0.439 to 0.561 and chat from
  0.657 to 0.912 as the rate rises (3-epoch runs), with every tool number flat or worse; the lowest rates keep the base model's writing
  best. The base model scored 0.611 on the stories set (20 dialogues), against 0.439 to 0.561 now: lower, but it is a different measurement
  (the base model is scored on text that follows a prompt it never saw, and on 20 of 300 dialogues), so no claim that SFT improved story writing.
- **Held-out is the real test, and it is a 25-point drop**: 99% right arguments on seen wordings, 67% on unseen ones. The misses read like
  paraphrase brittleness. Held-out samples from the chosen model: "work out 8 raised to the power 4" gave the expression `8 raised to the
  power 4` instead of `8 ** 4`; "On what day of the week does 2012-05-22 fall? Thanks!" got the reply "You're welcome!" with no date call;
  "Talk to you later!" got the "can't help" refusal. Correct: follow-ups that use the previous result ("Okay, now minus 50" ->
  `4096 - 50`, then "What if I add 4 to it?" -> `4046 + 4`), unit conversion and arithmetic with new phrasing, and chat.
- **Held-out bits per byte is lowest at the end of epoch 1** (0.044 for Muon 0.0015 at 3 epochs, 0.045 at 2) and rises a little after, as the
  in-distribution value keeps falling (0.015 -> 0.013): the extra epochs memorise the generator's phrasings. D-023 lists this as open.
- Samples from the chosen model (greedy, no tools run): "What is 17 times 23?" -> `<|tool_call|>{"name": "calculator", "arguments":
  {"expression": "17 * 23"}}<|end|>`; "Convert 5 miles to kilometers." -> a `convert` call with `mi` and `km`; "Hi! How are you today?" -> "I'm
  doing well, thank you! How can I help you today?"; a dragon-bakes story: coherent, repeats a sentence (an 18.9M model).

### Cost
| Kernel version | What | Session time |
|---|---|---|
| `tinygpt-sft` v1 | GPU test (1 min), sweep p9 (4 runs, 2 at a time), 4 evaluations; running 19:07 to 19:34 | about 0.45 h |
| `tinygpt-sft` v2 | GPU test, sweep p9b (2 runs, one per GPU), 2 evaluations; running 20:49 to 21:01 | about 0.20 h |
| **Total** | approved: about 0.4 h and 0.25 h expected | **about 0.65 h** |

The times come from one-minute status checks, so they are good to a minute or two. Kernel version 1's training itself took 7 to 8 minutes
per run; the first sweep's evaluations took 3 to 4 minutes more per pair.

## Phase 10: DPO and GRPO on tool calls (Kaggle 2 x T4)

Run on 2026-12-23/24 (D-025, D-026). Start model: the Phase 9 SFT model (Muon 0.0015, 2 epochs). Two Kaggle runs; the first one failed
and is reported below because the failure is a result too. One seed per method, no learning-rate search beyond the two DPO rates.

### Where RL can help: the probe (SFT model, 60 prompts per pool, 8 samples at temperature 1, laptop CPU)

| Prompts | Mean reward (sampled / greedy) | Groups of 8 with any spread | Groups where all 8 are perfect |
|---|---|---|---|
| ordinary tool turns | 0.999 / 1.000 | 2% | 98% |
| tool turns after a story: all | 0.894 / 0.917 | 17% | 78% |
| tool turns after a story: call turns | 0.827 / 0.857 | 10% | 76% |
| tool turns after a story: reply turns | 0.734 / 0.750 | | |
| answer turns | 0.980 / 1.000 | | |

RL learns only from groups whose samples differ. Ordinary tool turns are solved (nothing to learn); the story-then-tools turns are the
room, and about 14% of the call groups fail in all 8 samples (no good sample to reinforce).

### Run 1 (kernel v1, lr 1e-5 for both, DPO beta 0.1, no anchor): GRPO crashed, DPO collapsed

- GRPO crashed at its first step: the advantages were on the CPU, the model on the GPU (fixed; the laptop smoke test was CPU only).
- Pairs: 20,000 prompts requested, 55 minutes of sampling gave **2,321 pairs** (1,129 call, 711 reply, 481 answer turns; 2,221 from mixed
  prompts; chosen reward 0.987, rejected 0.049, 87% of the rejected answers scored 0).
- DPO (2 epochs, 274 steps): held-out pair accuracy 0.974, margin +11.7 (that is 117 nats of log-ratio at beta 0.1). The model it left is
  broken: bits per byte on the tool set 0.013 -> 0.398, stories 0.453 -> 1.062; valid calls on the ordinary tool set 100% -> 17.6%
  (calculator and convert 0%). Greedy samples show it opening almost every reply with `<|tool_call|>` and then degenerating
  (`{"{"{"{"`). Probable cause (a hypothesis, not isolated by an ablation): the DPO loss only sees the *difference* of the two
  likelihoods, so it can lower both; the rejected answers (junk that shares JSON tokens with the good ones) pulled the shared tokens down.

### Run 2 (kernel v2): the same 2,321 pairs, anchored DPO at two rates, GRPO at 5e-6

DPO: beta 0.3, 1 epoch (137 steps), plus the chosen-answer NLL anchor (RPO, Pang et al. 2024) with weight 1.0; learning rate 3e-6 (A) and
1e-6 (B). GRPO: lr 5e-6, 200 steps of 16 prompts x 8 samples, KL weight 0.02, 5.0 s per step on a T4 (about 17 minutes).
Held-out pair accuracy after DPO: A 0.940 (margin +2.7), B 0.862 (margin +1.8). The numbers are the whole frozen sets, one run each.
"Call result" = the call is valid and gives the right result; "reply: no call" = the turn should be plain text, and the model did not call.

| Set (turns) | Model | Call result | Call valid | Answer reports result | Reply: no call | Dialogues exact |
|---|---|---|---|---|---|---|
| tools, seen wordings (1,689) | SFT | 99.2% | 100.0% | 100.0% | 100.0% | 27.9% |
| | DPO A | 98.8% | 99.9% | 100.0% | 100.0% | 29.0% |
| | DPO B | 99.1% | 100.0% | 100.0% | 100.0% | 27.9% |
| | GRPO | 98.8% | 100.0% | 100.0% | 100.0% | 27.0% |
| heldout wordings (1,725) | SFT | 67.6% | 74.9% | 99.1% | 77.8% | 14.8% |
| | DPO A | 68.1% | 76.7% | 99.2% | 34.8% | 11.4% |
| | DPO B | 70.1% | 78.1% | 99.2% | 42.5% | 13.8% |
| | GRPO | 68.5% | 76.0% | 99.1% | 60.9% | 14.6% |
| **mixed**: story, then tools (1,157) | SFT | 86.6% | 87.6% | 99.8% | 100.0% | 20.7% |
| | DPO A | 94.2% | 97.7% | 100.0% | 99.1% | 25.0% |
| | DPO B | 94.0% | 97.6% | 100.0% | 98.2% | 25.7% |
| | GRPO | **95.3%** | **99.1%** | 100.0% | 100.0% | 25.7% |
| **mixed_heldout** (989) | SFT | 50.6% | 59.0% | 99.3% | 96.7% | 7.0% |
| | DPO A | 63.3% | 75.7% | 99.3% | 61.5% | 12.7% |
| | DPO B | 65.3% | 76.9% | 99.5% | 59.0% | 12.7% |
| | GRPO | 64.9% | 77.1% | 99.5% | 73.8% | 13.7% |

Bits per byte of the assistant text (lower is better; the SFT baseline came from the earlier run of the same model):

| Model | tools | heldout | stories | chat |
|---|---|---|---|---|
| SFT | 0.0130 | 0.0499 | 0.4532 | 0.6717 |
| DPO A | 0.0133 | 0.0505 | 0.4598 | 0.6770 |
| DPO B | 0.0131 | 0.0482 | 0.4550 | 0.6735 |
| GRPO | 0.0133 | 0.0494 | 0.4583 | 0.6773 |

GRPO training curve (means over 20 steps): reward 0.941 (steps 1-20) -> 0.975 (91-110) -> 0.983 (181-200); on the mixed prompts alone 0.925
-> 0.971 -> 0.980; the share of groups with any spread fell 0.19 -> 0.12 -> 0.08 (less left to learn); KL to the start model 0.007 -> 0.033 -> 0.040.

### What the numbers say

- **Both methods fix most of the mixed-conversation failure.** After a story, correct calls go from 86.6% to 94% to 95% (seen wordings)
  and from 50.6% to 63% to 65% (new wordings); valid calls on the seen mixed set from 87.6% to 99.1% with GRPO. GRPO is best or tied on
  every mixed number and keeps the plain-reply behaviour best, so GRPO is the Phase 10 model.
- **The gain is partly "call more often".** On the held-out wordings the share of reply turns where the model correctly writes plain
  text falls (mixed_heldout 96.7% -> 73.8% for GRPO, 59-62% for DPO; heldout 77.8% -> 60.9% for GRPO, 35-43% for DPO). The reward
  gives nothing for a correct reply except on prompts built for it, and calling is the safer guess. Plain replies are only 12% of
  the mixed_heldout turns, so the net is still positive, but this is a real cost and it is larger for DPO than for GRPO.
- **No harm to the model's text.** Bits per byte moves by at most 0.007 (stories 0.453 -> 0.458 for GRPO; 1%), and ordinary tool-call
  accuracy stays at 99% (it was already there; nothing to gain).
- **The wording gap is not closed.** Held-out wordings stay 25 to 30 points below seen wordings: RL on the data's own phrasings does not
  teach new phrasings. That needs more varied SFT data (the v2 plan).
- **Anchor and rate matter.** The same pairs and the same code, with 1e-5, beta 0.1 and no anchor, destroyed the model; with 3e-6 or 1e-6,
  beta 0.3 and the anchor it did not. We did not ablate the three changes one by one.
- Caveats: one seed, no confidence intervals (a difference of one or two points on 989 to 1,725 turns is within noise; the 8 to 15 point
  mixed gains are not), the pairs were built from the SFT model only (no second round), and the evaluation is per turn on gold histories.

### Cost
| Kernel version | What | Session time |
|---|---|---|
| `tinygpt-rl` v1 | tests, SFT mixed baseline, 55 min of pair building, DPO, evaluations; GRPO crashed at once; 23:58 to 01:17 | about 1.3 h |
| `tinygpt-rl` v2 | two anchored DPO runs and GRPO (200 steps) in parallel, three evaluations; 08:48 to 09:13 | about 0.4 h |
| **Total** | approved: about 1.4 h (cap 2.0 h) and about 1.0 h (cap 1.5 h) | **about 1.7 h** |

## Phase 11: inference, int8 and whole conversations (Kaggle T4, laptop CPU)

Run on 2026-12-24 (D-027). Model: the Phase 10 GRPO model (18.88M parameters, 72.3 MB in fp32). Decoding speed on one T4 (kernel
`tinygpt-infer`, versions 1 and 2); whole-conversation and int8 quality on both T4s. One run each.

### Speed: a decode step costs about 9 ms at any batch size (batch 1 to 32, prompt 128 tokens, 128 new tokens, best of 3)

"Eager" is the normal PyTorch decode with the KV cache; "graph" replays one recorded CUDA graph per step (`inference/static_decode.py`,
fixed shapes, the whole cache attended with a mask). The graph writes exactly the same tokens as eager in every row (100.0%).

| Precision | Weights | Batch | Eager tok/s (ms/step) | Graph tok/s (ms/step) | Graph vs eager |
|---|---|---|---|---|---|
| fp32 | 72.3 MB | 1 | 109 (9.14) | 327 (3.05) | 3.0x |
| | | 8 | 877 (9.12) | 1,452 (5.51) | 1.7x |
| | | 32 | 3,420 (9.36) | 2,040 (15.68) | **0.6x** |
| fp16 | 36.1 MB | 1 | 92 (10.89) | **407** (2.46) | 4.4x |
| | | 8 | 690 (11.60) | **2,226** (3.59) | 3.2x |
| | | 32 | 2,860 (11.19) | **4,141** (7.73) | 1.4x |
| int8 weights, fp32 activations | 18.4 MB | 1 | 92 (10.93) | 282 (3.54) | 3.1x |
| | | 8 | 718 (11.14) | 1,289 (6.21) | 1.8x |
| | | 32 | 2,829 (11.31) | 1,919 (16.67) | 0.7x |
| int8 weights, fp16 activations | 18.2 MB | 1 | 79 (12.62) | 335 (2.99) | 4.2x |
| | | 8 | 621 (12.88) | 1,890 (4.23) | 3.0x |
| | | 32 | 2,418 (13.24) | 3,717 (8.61) | 1.5x |

KV cache at 1,024 positions: 8 MB per row in fp32 (4 MB in fp16): 256 MB at batch 32. Decoding with and without the cache, batch 1,
64 new tokens: **0.99x on the T4** (the cache saves nothing: the step is launch-bound, a longer sequence costs no more) and **3.6x to 3.8x
on the laptop CPU** (where arithmetic is the cost).

### Speed on the laptop CPU (i3-N305, 8 cores, batch 1, 32 new tokens)

fp32 32-33 ms per step (30 tok/s); int8 54-60 ms per step (17-19 tok/s): the int8 weights are turned back into floats on every step.

### Quality of int8 (weights, embedding and tied head; per-row absmax scales)

Teacher-forced next-token agreement with fp32 on the fp32 model's own sequences (random prompts): 98.4% (batch 1), 99.5% (batch 8),
99.6% (batch 32). Whole frozen sets, GPU:

| | tools: call result | heldout | mixed | mixed_heldout | bpb tools / heldout / stories / chat |
|---|---|---|---|---|---|
| fp32 | 98.8% | 68.5% | 95.3% | 64.9% | 0.01329 / 0.04945 / 0.4583 / 0.6773 |
| int8 | 98.8% | 68.5% | 95.3% | 64.9% | 0.01328 / 0.04981 / 0.4584 / 0.6775 |

The correct-call rates are equal to the digit on all four sets; valid calls and reply decisions move by at most 3 points on the 122-turn
reply sets (a few turns flipping), bits per byte by at most 0.0004.

### Whole conversations (the agent of `agent/loop.py` lives with its own earlier replies; 150 dialogues per set, greedy decoding)

Per-turn tests (Phase 9, 10) feed the gold conversation. Here the agent gets only the user messages, keeps its own answers, runs its own
tool calls, and a turn passes if its tool results equal the gold results and the final text reports the last one (reply turns: text, no
call). A conversation passes if every scored turn does. With 150 dialogues one set's standard error is about 4 points for the
conversation rates, 2 to 3 for the turn rates.

| Set (scored turns) | Model | Conversations all right | Turns right | Tool turns | Reply turns | 1st / 2nd / 3rd turn |
|---|---|---|---|---|---|---|
| tools (323) | SFT | 99.3% | 99.7% | 99.6% | 100.0% | 100 / 100 / 100 |
| | GRPO | 98.0% | 99.1% | 98.9% | 100.0% | 99 / 99 / 100 |
| | GRPO int8 | 98.0% | 99.1% | 98.9% | 100.0% | 99 / 99 / 100 |
| heldout (272) | SFT | 57.3% | 69.9% | 67.1% | 82.0% | 70 / 68 / 74 |
| | GRPO | 56.0% | 68.4% | 67.6% | 72.0% | 67 / 71 / 74 |
| | GRPO int8 | 54.7% | 67.6% | 68.0% | 66.0% | 65 / 68 / 76 |
| **mixed** (320) | SFT | 74.0% | 86.6% | 83.7% | 100.0% | 88 / 84 / 87 |
| | GRPO | **92.7%** | **96.6%** | 95.8% | 100.0% | 99 / 95 / 93 |
| | GRPO int8 | 92.0% | 96.2% | 95.4% | 100.0% | 99 / 95 / 91 |
| **mixed_heldout** (267) | SFT | 41.3% | 56.2% | 46.0% | 98.1% | 60 / 54 / 50 |
| | GRPO | 51.3% | 64.8% | 61.9% | 76.9% | 65 / 62 / 72 |
| | GRPO int8 | 54.0% | 66.3% | 63.3% | 78.8% | 68 / 61 / 72 |

### What the numbers say

- **GRPO's gain survives whole conversations.** After a story, fully correct conversations go 74.0% -> 92.7% (seen wordings; tool
  turns 83.7% -> 95.8%) and 41.3% -> 51.3% (new wordings, about two standard errors). Tool turns after the model's own earlier answers are
  about as good as after gold ones (95.8% against 95.3% on mixed, 61.9% against 64.9% on mixed_heldout): earlier mistakes do not compound much at
  two to three turns. Later turns are not clearly worse (99/95/93 against 88/84/87 before).
- **The cost of Phase 10 shows again:** reply turns on new wordings fall (heldout 82% -> 72%, mixed_heldout 98% -> 77%): the model calls tools
  when plain text is right.
- **int8 changes nothing we can measure.** Per-turn tool numbers equal to the digit, conversations within noise (the sets that moved did
  so in both directions), bits per byte within 0.0004. It costs a quarter of the memory (18.4 against 72.3 MB).
- **int8 does not make decoding faster in PyTorch** (eager 79-92 tok/s against 109 for fp32 at batch 1): without a fused kernel the
  weights are converted to floats on every step. On this model the saving is memory only.
- **The T4 decode step is launch-bound, not memory-bound.** About 9 ms per step at batch 1, 8 and 32 (throughput grows linearly with the
  batch up to 32), fp16 is not faster than fp32, the KV cache does not help. A CUDA graph removes the launch overhead: 2.5 to 3 ms per step at
  batch 1 (fp16: 4.4x), 3.6 ms at batch 8 (3.2x). At batch 32 the graph attends over all 1,024 cache positions for every step instead of the
  filled part, and in fp32 that loses to eager (0.6x); fp16 with a graph still wins (1.4x, 4,141 tok/s, the best throughput measured).
- **Best configurations:** latency, fp16 + graph at batch 1 (407 tok/s, 3.7x the fp32 eager 109); throughput, fp16 + graph at batch 32 (4,141
  tok/s, 1.2x the fp32 eager 3,420); memory, int8 weights (18 MB).
- Caveats: one model, one GPU type, one seed; the graph decoder is not wired into the web server (the demo runs on the CPU); batching needs
  equal-length prompts (no left-padding); speeds are of the decode loop alone (prefill excluded); the laptop numbers are noisy (other programs
  running); the whole-conversation sets are the first 150 dialogues of each frozen set.

### Cost
| Kernel version | What | Session time |
|---|---|---|
| `tinygpt-infer` v1 | speed benchmark (GPU 0), int8 evaluation, whole-conversation evaluation of GRPO fp32, GRPO int8 and SFT; 09:31 to 10:13 | about 0.7 h |
| `tinygpt-infer` v2 | the benchmark again with the CUDA-graph decoder and the shared int8 head; 10:22 to 10:26 | about 0.1 h |
| **Total** | | **about 0.8 h** |

## Ablation tables (Phases 6-7)

Fixed-token comparison at N tokens, plus fixed-time comparison at T minutes; at least 2 seeds where affordable.

### Table #1: the recipe (Phase 6)

**1a. The proxy** (width 128, 3.67M parameters, 50M tokens). The reference is the baseline of stage C3: Muon (spectral, lr
0.01), WSD with a 20% linear decay, 32,768 tokens per step, tied head, SwiGLU, val bpb 0.6552 +-0.0021 (3 seeds); the other
rows are one seed unless an n says otherwise. "Std. errors" = difference / (0.003 x sqrt(1/n + 1/3)). "@ equal time" corrects the
value for the speed relative to the reference, with the proxy's slope of 0.0362 bpb per doubling of tokens, wherever the speed
differs by more than 5%.

| Variant | Params | Val bpb @ 50M tokens | vs reference (std. errors) | Speed | Val bpb @ equal time | Verdict |
|---|---|---|---|---|---|---|
| **Reference**: Muon (spectral, lr 0.01), WSD 20% linear, 32k tokens/step | 3.67M | 0.6552 +-0.0021 (n=3) | | 1.00x | same | |
| AdamW (lr 4e-3 / 8e-3, tuned) | 3.67M | 0.6820 +-0.0028 (n=8) | +0.0268 (+13.2) | 1.02x | same | **worse: Muon adopted** |
| Muon, rms scale (lr 0.004) | 3.67M | 0.6541 | -0.0012 (-0.3) | 1.00x | same | equal; spectral kept (its rate transfers across width; rms's best rate fell with width) |
| Muon lr 0.005 | 3.67M | 0.6562 | +0.0009 (+0.3) | 0.97x | same | equal (optimum 0.0064 to 0.0082) |
| Muon lr 0.02 | 3.67M | 0.6603 | +0.0051 (+1.5) | 0.96x | same | equal within noise, trending worse |
| Cosine instead of WSD (from scratch) | 3.67M | 0.6555 | +0.0003 (+0.1) | 1.00x | same | equal; WSD kept (one run serves every budget) |
| WSD with sqrt decay | 3.67M | 0.6519 | -0.0033 (-1.0) | 1.00x | same | marginal gain, one seed |
| WSD decay 10% (linear) | 3.67M | 0.6626 | +0.0073 (+2.1) | 1.00x | same | worse |
| WSD decay 40% (linear) | 3.67M | 0.6492 | -0.0060 (-1.7) | 1.00x | same | better on a short run, below 2 std. errors |
| 16k tokens/step (lr 0.007) | 3.67M | 0.6595 | +0.0043 (+1.2) | 0.93x | 0.6635 (+2.4) | no better, slower: worse at equal time |
| 64k tokens/step (lr 0.014) | 3.67M | 0.6639 | +0.0087 (+2.5) | 1.03x | same | worse |
| 128k tokens/step (lr 0.01) | 3.67M | 0.6889 | +0.0337 (+9.7) | 1.04x | same | much worse |
| 256k tokens/step (lr 0.014) | 3.67M | 0.7690 | +0.1137 (+32.8) | 0.92x | 0.7733 (+34.1) | much worse |
| Logit soft-cap 30 | 3.67M | 0.6545 +-0.0022 (n=3) | -0.0007 (-0.3) | 0.85x | 0.6631 (+3.2) | no gain, 15% slower: **worse at equal time** |
| z-loss 1e-4 | 3.67M | 0.6548 +-0.0020 (n=3) | -0.0004 (-0.2) | 0.99x | same | no effect |
| ReLU^2 MLP (ffn 576, same params) | 3.67M | 0.6537 +-0.0023 (n=3) | -0.0015 (-0.6) | 1.00x | same | no effect |
| Untied head, normal init | 5.77M | 0.6571 +-0.0021 (n=3) | +0.0018 (+0.7) | 0.98x | same | no effect, +2.1M params |
| Untied head, zero init | 5.77M | 0.6533 +-0.0004 (n=3) | -0.0020 (-0.8) | 1.01x | same | no effect, +2.1M params |

**1b. The 19M model** (d384, 18.88M parameters, 100M tokens, one AdamW run per row, two Muon seeds). Std. errors as in D2.

| Variant | Tokens | Training time | Val bpb | vs Muon (std. errors) | Verdict |
|---|---|---|---|---|---|
| **Muon** (spectral lr 0.007 from the proxy, fp16 Newton-Schulz), seeds 1337 / 1338 | 100M | 21.4 / 23.9 min | **0.5352** / **0.5352** | | reference |
| AdamW (lr 2e-3) | 100M | 20.8 min | 0.5513 | +0.0161 (+4.4) | **worse at equal tokens** |
| AdamW, interpolated to Muon's training time | 103M | same as Muon's | 0.5497 (estimate) | +0.0145 (+4.0) | **worse at equal time** |
| AdamW with 11% more tokens | 111M | 25.8 min (8% more than Muon) | 0.5454 | +0.0102 (+2.8) | worse even with more time |

**1c. Tokenizer size** (width 128, 250 MB of training text each, best of three Muon rates; the std. error of a difference of
two single runs is 0.0042).

| Vocab | Params | Val bpb | Text MB/s | Verdict |
|---|---|---|---|---|
| 8,192 | 2.62M | 0.6466 (lr 0.007) | 1.17 | ties with 16k; 31% faster |
| 16,384 | 3.67M | 0.6464 (lr 0.007) | 0.89 | reference (the tokenizer in use) |
| 32,768 | 5.77M | 0.6451 (lr 0.014, the grid's edge) | 0.73 | ties with 16k; 19% slower |

### Table #2: architecture (Phase 7)

One variant instead of the planned four (D-017); the 19M model, 100M tokens, the D2 recipe; the reference is the pair of dense Muon runs
of stage D2. "@ equal time" adds what the dense model gains from the extra tokens its speed advantage buys (0.037 bpb per doubling), at the
pilot's mean speed ratio (the MoE runs at 0.79x) and, in brackets, at the bench's (0.64x).

| Variant | Params (total / active) | Val bpb @ 100M tokens | vs dense (std. errors) | Speed | Val bpb @ equal time | Verdict |
|---|---|---|---|---|---|---|
| **Dense** SwiGLU 1,024 (reference, 2 seeds) | 18.88M / 18.88M | 0.5352, 0.5352 | | 1.00x | same | reference |
| MoE: 16 routed (128) top 6 + shared (256), 2 seeds | 30.73M / 18.93M | 0.5208, 0.5214 | -0.0141 (-4.7) | 0.79x (bench 0.64x) | 0.5336 [0.5446] | better at equal tokens, not at equal time: **not adopted for the main run** |
| MLA | not built | | | | | study note: the cache is already 4.0 KiB per token, MLA would hold 4.5 |
| MTP | not built | | | | | study note: +43% matmul work for the extra head |
| Sliding-window attention | not built | | | | | study note: nothing to save at a 1,024-token context |

