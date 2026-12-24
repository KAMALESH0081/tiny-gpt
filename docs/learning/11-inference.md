# Phase 11: inference, int8 and the agent (study note)

## What we built
- **Own int8 weight-only quantization** (`inference/quant.py`). Each row of a weight matrix gets one scale, `scale = max|w| / 127`, and is
  stored as `round(w / scale)` in int8. The scale belongs to the output channel, so it can be applied after the matrix product:
  `x @ (q * scale).T = (x @ q.T) * scale`. The embedding and the tied output head are quantized too (one matrix, stored once).
- **A CUDA-graph decoder** (`inference/static_decode.py`, `StaticKVCache`). One decode step is recorded once and replayed with one launch.
- **Whole-conversation evaluation** (`eval/agent_eval.py`, `scripts/eval_agent.py`): the agent answers a dialogue using its *own* earlier
  replies, not the gold ones.
- **A streaming chat in the terminal** (`scripts/chat.py`), a speed and memory benchmark (`scripts/bench_infer.py`).

## What we saw
1. **Measure before optimizing.** The first benchmark said a decode step costs 9 ms at batch 1, 8 *and* 32, and that the KV cache gave no
   speedup on the GPU (it gives 3.7x on the CPU). The GPU was idle most of the time: a step is about a hundred tiny kernels and the Python that
   launches them is the bottleneck ("launch-bound"). Smaller numbers (fp16, int8) cannot help a problem that is not about bytes or flops.
2. **A CUDA graph fixes launch overhead.** Recording the step needs fixed shapes: the position in a tensor, the cache written with
   `index_copy_`, attention over the whole cache under a mask. Result: 9 -> 2.5-3 ms at batch 1, identical tokens. The price: at batch 32 the
   graph reads the full cache each step and fp32 gets *slower* (0.6x). Every optimization has a regime where it loses; the table shows it.
3. **int8 is a memory tool, not a speed tool, in plain PyTorch.** The weights are converted back to floats on every step (an extra pass), so
   decoding is a little slower. The model is 4x smaller and loses nothing we can measure. Speed would need a fused kernel that multiplies int8
   directly.
4. **`Module.to()` can quietly undo sharing.** Two modules holding "the same" buffer got two copies on the GPU (+6 MB). Sharing the *module*
   (`QuantTiedHead` holds the embedding) survives conversion.
5. **Whole conversations are the honest test.** Per-turn tests hand the model the gold history; a user does not. The Phase 10 gain held up
   (74% -> 93% of conversations fully right after a story), and mistakes compounded little over 2-3 turns. The cost of Phase 10 also held:
   the model still calls tools too eagerly on unfamiliar wordings.

## Numbers
docs/EXPERIMENTS.md, Phase 11; decision D-027.

## To explore next
- A fused int8 matmul (Triton) to turn the memory saving into speed; int4 with group scales.
- The CUDA graph inside `Agent` and the server; paged or length-limited attention so that big batches do not read an empty cache.
- Left-padded batches for prompts of different lengths; speculative decoding with a 2M draft model.
