# Phase 5: Performance: what to learn

## What was built
`scripts/bench.py` (benchmark + profiler), `src/tinygpt/utils/perf.py` (FLOPs and MFU), `src/tinygpt/utils/dist.py`
(data parallelism), `src/tinygpt/model/loss.py` (chunked cross-entropy), the flags `train.compile_mode`,
`optim.foreach`, `model.ce_chunk_tokens`, `model.checkpoint_blocks`, `tests/test_gpu.py` (runs on Kaggle),
`configs/kaggle_t4x2.yaml`, and a 2-GPU Kaggle launcher.

## Key ideas
1. **Measure before optimizing.** The roadmap had seven ideas; the profile said the optimizer was under 1% of the step,
   so one whole item turned out worthless. Without the profile we would have built it and believed it helped.
2. **Compute-bound vs memory-bound.** A matrix multiply does many FLOPs per byte it moves (compute-bound). An elementwise
   op (RMSNorm, RoPE, `silu(a) * b`, a dtype cast) does almost none, so its time is just bytes moved / memory bandwidth.
   In the eager model matmuls were only 20% of GPU time; the rest was memory-bound ops each reading and writing the
   activations again.
3. **Why `torch.compile` gives ~1.75x:** it fuses a chain of elementwise ops into one kernel that reads and writes once. It also
   fused the log-softmax so the big fp32 logits are not stored (peak memory 7.0 -> 3.7 GB). After compile the matmuls are 45%
   of GPU time.
4. **MFU = useful FLOPs/s ÷ the chip's peak.** FLOPs per token = 6·N (weights: 2 forward + 4 backward) + 12·L·d·T (attention).
   For our model that is 151 MFLOPs/token. 47k tok/s is 7.1 TFLOPS = 11% of a T4's 65; 2×T4 compiled is ~18%. A power-limited
   T4 sustains maybe 30-40% on big matrices, and our matrices are small (d = 384), so ~20% is a decent place to be.
5. **Data parallel, done by hand.** Every GPU holds the full model, runs forward+backward on its share of the same global
   batch, then the gradients are summed (all-reduce) so every GPU takes the identical step. Three details make it correct:
   divide each loss by the *global* number of micro-batches (so the sum is the mean), all-reduce *once per optimizer step*
   (not per micro-batch), and all-reduce *before* clipping (so every GPU sees the same norm and skip decision).
   Because the global batch does not depend on the GPU count, a checkpoint resumes on 1 or 2 GPUs.
6. **Memory flags trade speed for memory.** Chunked loss recomputes the LM-head matmul per chunk; activation checkpointing
   recomputes whole blocks. Both cost 4-23% speed and are pointless when everything already fits (it does: 3.7 GB of 15).
7. **Negative results are results.** `foreach` AdamW: no gain, because the update is limited by memory bandwidth, not by
   kernel launches. `max-autotune`: no gain, 5x slower compile. CUDA graphs: crashed, and would not help because the GPU,
   not the CPU, is the bottleneck. A bigger micro-batch: slower. Each one is a row in the table and a line in D-013.
8. **Benchmark hygiene.** The same code varied ~10% between Kaggle sessions (shared hosts, heat), so compare only rows
   measured in one session. Warm up before timing, synchronise the GPU around timed regions, and put the risky variants last.

## Try it
```powershell
pytest tests/test_perf.py tests/test_distributed.py tests/test_loss.py tests/test_foreach.py -v
python scripts/bench.py configs/debug_cpu.yaml --steps 3 --warmup 1         # phase breakdown on the laptop
python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train.py configs/debug_cpu.yaml `
    data.data_dir=D:/tinygpt_data model.vocab_size=16384 train.grad_accum_steps=2 train.max_steps=8
```
The second command trains with 2 CPU processes; with `USE_LIBUV=0` set if Windows complains about libuv.
On Kaggle use `configs/kaggle_t4x2.yaml` and `notebooks/kaggle/train_kaggle.py`.

## What the measurements showed (Kaggle 2×T4, 2026-12-22)
- One T4, eager: 47k tok/s, 10.9% MFU. Compiled: 78-90k (1.66-1.87x). Two T4s compiled: 149-175k tok/s (3.2-3.4x overall).
- Real training loop on both GPUs: **160.9k tok/s sustained**, same learning curve as the first run (val bpb 0.8212 vs 0.8236
  at step 250). One epoch: 2.34 h before, about 40 min now.
- Profile of the compiled step: matmuls 45%, attention 30% (a T4 has no FlashAttention, so it uses an older kernel),
  fused loss 3%, the rest 22%. The all-reduce costs 4.6% of the step.
- What is left: attention and the all-reduce overlap, both small or hard. The big wins are done; Phase 6 goes back to *quality*.
