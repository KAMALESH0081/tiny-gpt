# Phase 4: Training engine: what to learn

## What was built
`src/tinygpt/optim/` (`adamw.py`, `schedules.py`, `loss_scaler.py`) and `src/tinygpt/training/`
(`trainer.py`, `checkpoint.py`, `logger.py`), `scripts/train.py`, `notebooks/kaggle/` launcher.

## Key ideas
1. **Adam = momentum + per-parameter step size.** m tracks the mean gradient, v the mean squared gradient; the
   update is m̂/(√v̂+eps). Bias correction fixes the zero-start. **AdamW** shrinks weights directly instead of
   adding wd·p to the gradient. Our implementation matches PyTorch's to ~1e-6 (tested).
2. **Weight decay only on matrices.** Norm gains are not "weights to regularize".
3. **Gradient accumulation** simulates a big batch: sum micro-batch gradients (loss/accum), step once.
   Tokens/step = micro_batch × accum × seq_len (65,536 by default).
4. **Clipping** the global gradient norm to 1.0 stops one bad batch from wrecking the weights.
5. **fp16 needs loss scaling:** small gradients underflow, so scale the loss up, unscale before the step, skip
   the step on overflow and adapt the scale. fp32/bf16 don't need it.
6. **LR schedule:** warmup protects Adam while v is still unreliable. WSD keeps LR flat then decays at the end,
   so you can extend or stop a run anywhere: perfect for short free GPU sessions.
7. **Exact resume** = atomic checkpoints + a data stream that is a pure function of (seed, step).
8. **Bits-per-byte** (val_loss / ln 2 / bytes_per_token) is the tokenizer-independent quality metric.

## Try it
```powershell
pytest tests/test_training.py -v
python scripts/train.py configs/debug_cpu.yaml data.data_dir=D:/tinygpt_data train.max_steps=20 model.vocab_size=16384
```
Run the same command twice: the second run resumes. Look at `runs/<name>/metrics.csv`.

## What the real runs showed (Kaggle T4, 2026-12-22)
- **fp16 + our own loss scaler works:** 0 skipped steps over 5,800 steps; the scale grew to 2,097,152 and stayed there.
- **Resume across sessions works:** attaching the previous kernel's output restored step 197 and continued to 400.
- **Cold reads matter:** memory-mapped shards on the input mount gave 4-29k tok/s; copying to local /tmp first gave a steady 46k.
- **First baseline:** one epoch of TinyStories (380M tokens, 2.34 h) reaches **0.486 bits per byte** (val loss 1.406). The curve
  drops fast early (0.82 -> 0.62 in the first 1,000 steps), flattens in the stable phase, then falls again in the
  WSD decay phase (0.519 @5000 -> 0.486 @5800). That last drop is the reason WSD ends with a short decay.
- **Utilisation is low (~11% MFU, one of two GPUs):** this is the target of Phase 5. (An earlier version of this note said ~8%; that left out the attention FLOPs.)
