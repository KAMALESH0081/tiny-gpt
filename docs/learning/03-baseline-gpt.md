# Phase 3: Baseline GPT: what to learn

## What was built
`src/tinygpt/model/`: `norm.py` (RMSNorm), `rope.py`, `mlp.py` (SwiGLU), `attention.py` (GQA + QK-Norm,
manual and SDPA), `kv_cache.py`, `gpt.py` (blocks, init, tied head, loss).
`src/tinygpt/inference/`: `sampling.py` (temperature, top-k, top-p, min-p), `generate.py` (cached generation).
`scripts/model_summary.py`: parameter breakdown and KV-cache sizes.

## Key ideas
1. **Pre-norm + residual stream.** Each block *adds* to the stream; the norm sits inside the branch.
   Scaled init (1/sqrt(2·layers)) keeps the stream's variance from growing with depth.
2. **RoPE rotates q and k by position.** The score q·k then depends only on the *relative* distance
   (tested). No position table to learn.
3. **GQA shares K/V across groups of query heads.** At the default size this makes the KV cache 3x
   smaller (4 vs 12 KiB/token) while attention parameters shrink from 4.7M to 3.2M.
4. **QK-Norm bounds attention logits**, which matters in fp16 (GTX 1060, T4).
5. **SwiGLU:** a gated MLP; hidden size 8/3·d keeps parameters equal to a 4·d GELU MLP.
6. **Weight tying:** the embedding is 33% of this model; sharing it with the output head saves 6.3M parameters.
7. **KV cache:** past keys/values never change under causal attention, so decoding costs O(T) per token
   instead of O(T²). Equality with full recompute is tested to ~1e-6.
8. **Correct → fast:** the hand-written attention is the reference; SDPA is checked against it.

## Things worth experimenting with
```powershell
pytest tests/test_model.py -v
python scripts/model_summary.py configs/base.yaml --time
python scripts/model_summary.py configs/base.yaml model.n_kv_head=6   # MHA: KV cache 3x bigger
python scripts/model_summary.py configs/base.yaml model.n_layer=12 model.d_model=512 model.n_head=8 model.n_kv_head=2
```
A fresh model's loss should be about ln(vocab) = 9.7 for 16,384 tokens; Phase 4 will watch it fall.
