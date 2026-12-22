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
