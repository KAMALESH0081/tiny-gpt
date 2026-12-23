# Phase 7: Mixture of experts, and three architectures we left out: what to learn

## What was built
- `src/tinygpt/model/moe.py`: the mixture-of-experts layer (`model.mlp=moe`, fields `moe_*` in `ModelConfig`), and
  `GPT.balance_moe()`, the load-balancing step the trainer calls after every optimizer step.
- Plumbing: the router goes to AdamW and the experts to Muon (`optim/build.py`), `all_reduce_inplace` sums the expert
  counts over GPUs (`utils/dist.py`), `moe_max_load` / `moe_drop` columns in `metrics.csv`, active parameters in
  `result.json`, `scripts/model_summary.py` and the MFU formula (`utils/perf.py`).
- Tests: `tests/test_moe.py` (8, CPU, 3 s) and two GPU tests in `tests/test_gpu.py` (`-k moe`, passed on a T4).
- One experiment: `configs/sweeps/p7a-moe-pilot.yaml`, two MoE runs at 100M tokens against the two dense stage-D2 runs.
- **Not built:** MLA, MTP and sliding-window attention (study note at the end, with the numbers that decided it).

## Key ideas: the mixture of experts
1. **Total parameters hold knowledge, active parameters set the cost.** A dense MLP sends every token through the same
   weights. A MoE keeps many small MLPs ("experts") and sends each token through a few. Ours has 30.73M parameters, but a
   token only touches 18.93M of them, so the FLOPs per token equal those of the 18.88M dense model. Always report both
   numbers, and compute MFU on the *active* ones (the idle experts do no work).
2. **Fine-grained experts plus a shared expert (DeepSeekMoE, Dai et al. 2024).** Instead of 4 big experts with top-1 or
   top-2, use 16 small ones with top-6: a token can combine C(16,6) = 8,008 different sets of specialists instead of 16. One
   expert (the shared one) sees every token, so common knowledge lives there once and the routed experts are free to specialize.
3. **The router is a tiny classifier.** `scores = sigmoid(W x)` with W of shape 16 x 384. DeepSeek-V3 uses a sigmoid per expert
   instead of a softmax across experts: the scores are independent, and the weights are normalized *after* choosing the
   top-k. The router runs in fp32 even under fp16 autocast, because picking the top-k is a hard decision and fp16 scores tie.
4. **Experts collapse unless something balances them.** An expert that gets more tokens gets more gradient, gets better,
   and attracts more tokens: a few experts end up doing everything and the rest never learn. The classic cure is an
   *auxiliary loss* (Switch Transformer: alpha x E x sum of load-fraction x probability-fraction) that pushes towards a uniform
   split, but its gradient fights the language-modelling gradient and alpha has to be tuned. DeepSeek-V3 (Wang et al. 2024,
   "auxiliary-loss-free") puts a **bias on the routing score used only for choosing**, and moves it by a fixed step after every
   optimizer step: `bias += 0.001 x sign(mean load - load)`. No gradient flows into it, and the gate weights use the unbiased
   score, so it changes *who* runs, not *how much they count*. Our test starts an expert 0.3 too attractive and watches the
   busiest expert fall from 2.59x its fair share to 1.05x in 100 steps.
5. **Static shapes: the capacity.** How many tokens each expert gets depends on the data, but `torch.compile` (and a GPU kernel
   in general) wants fixed shapes. So every expert has `capacity = 1.25 x tokens x 6 / 16` slots. The tokens are scattered
   into an `(experts, slots, d)` buffer, three batched matmuls run all experts at once, and the results are gathered back. An
   expert asked for more than its capacity *drops* the latest arrivals: their contribution from that expert is zero (the
   residual path and the other experts still carry them). At initialization 4.9% of the assignments overflow, because the
   busiest expert gets 2.07x its fair share; the balancing bias is what should bring that down, and the run logs it.
6. **Training drops, inference does not.** Dropping depends on which other tokens are in the batch, which is fine as a training
   regularizer but wrong for generation: a one-token decode step would never drop, and the full forward could. So evaluation and
   cached decoding use capacity = all tokens, and a test checks that cached decoding equals the full forward.
7. **A MoE is slower than its FLOPs say.** The active FLOPs match the dense model, yet the layer runs at **0.64x the
   speed** (57.9k against 90.0k tokens/s): the dispatch is gathers and scatters (memory-bound, not tensor-core work), the padded
   buffers add 25% more matmul work, and each expert's matrices are 384 x 128, too small to fill a GPU. MoE gains in the
   literature come with large models, many GPUs and a lot of memory per GPU; at 19M parameters on one T4 the overheads are
   not hidden by anything.
8. **Muon sees each expert as a matrix.** The experts are separate 2-D weights, so Muon orthogonalizes each on its own, which
   is the natural reading ("one linear map, one polar factor"). The foreach path stacks equal-shaped matrices, so 16 experts
   cost one Newton-Schulz call per shape. The router stays on AdamW with the embedding.
9. **How to judge it fairly.** "Better at equal tokens" is not enough when the MoE costs 1.55x per token: give the dense model
   the same *time* and it sees 1.55x the tokens. With the measured slope of 0.037 bpb per doubling of tokens, that is
   log2(1.55) x 0.037 = 0.023 bpb the MoE has to win before it breaks even, plus the noise. The pilot's rule was written down
   before it ran, so the result could not be argued into a win afterwards.

## Study note: three architectures we left out (numbers, not code)
Each idea is real and used in frontier models. Each fails one test here: *does it help a 19M model with a 1,024-token context
and a 16k vocabulary, on a free T4?*

**MLA, multi-head latent attention (DeepSeek-V2, 2024).** Instead of caching a key and a value per head, project the hidden
state down to one small latent vector, cache that, and rebuild keys and values from it with up-projections (at inference the
up-projections are folded into the query and output matrices, so the full keys are never built). Because RoPE depends on position and
does not commute with an up-projection, a small separate RoPE key is cached next to the latent. DeepSeek-V2 reports a 93% smaller
KV cache than DeepSeek 67B. *Here:* grouped-query attention with 2 KV heads already caches 2 x 2 x 64 x 2 bytes = 512 bytes
per layer, **4.0 KiB per token** (12.0 KiB with 6 KV heads, which is what MLA would be compared with). An MLA cache at
DeepSeek's proportions (a latent four head-dimensions wide = 256, plus a 32-wide RoPE key) is 288 values = 576 bytes per layer, **4.5
KiB per token**, more than we have. A 1,024-token sequence's cache is 4 MiB; the cache is not our bottleneck. MLA also makes the
Phase 11 decoder harder (the absorbed-matrix trick has its own code path). Revisit if the context grows to 8k or more.

**MTP, multi-token prediction (Gloeckle et al. 2024; DeepSeek-V3, 2024).** Besides the next token, the model predicts the token
after it from the same position, through an extra module. The training signal is denser (each hidden state must also carry
information about a more distant future) and the extra head can later drive speculative decoding. The studies report the benefit
growing with model size, and the smallest models in the first study did not benefit. *Here:* the 16,384 x 384 output head is 6.3M of
the 18.9M matmul weights (**33% of the matmul work**), and DeepSeek-V3's MTP module re-runs it, plus a projection (0.3M) and one
transformer block (1.6M): 8.2M extra matmul weights per token, **+43%** compute, to predict one more token. A free-lunch trade at
37B active parameters is an expensive one at 19M. Revisit for speculative decoding in Phase 11, where the *speed* gain is the
point, not the loss.

**Sliding-window and local/global attention (Longformer, Beltagy et al. 2020; Mistral 7B; Gemma 2 and 3 interleave local and
global layers).** A token attends only to the last W tokens in most layers, so attention cost and cache stop
growing with the context. *Here:* the context is 1,024. Counting multiply-adds per token and layer, the two attention matmuls
(QK^T and PV, average causal length 512) are about 0.39M against 1.57M for the layer's weights, so attention is roughly a
fifth of a block and a window of 256 would save about 15% of the block FLOPs in the layers that use it (our estimate by
counting, not a measurement). Realizing even that needs a block-sparse kernel: PyTorch's attention on a T4 (sm75) has no flash
kernel, and a masked `scaled_dot_product_attention` still computes the full score matrix. The method is for contexts of 8k or more.

## What the pilot showed, and how to read it
Two MoE runs against the two dense runs of Phase 6, 100M tokens each, same recipe:

| | Val bpb | Tokens/s per GPU | Verdict |
|---|---|---|---|
| Dense (2 seeds) | 0.5352, 0.5352 | 77.8k, 69.7k | reference |
| MoE (2 seeds) | **0.5208, 0.5214** | 57.8k, 58.8k | 0.0141 better at equal tokens, 4.7 standard errors |

- **At equal tokens the MoE wins clearly**, and the gap is there from the first evaluation (-0.011 at 20% of the run) to the last (-0.014).
  More parameters, same active compute, lower loss: the textbook claim holds at 19M parameters too.
- **At equal time it does not.** It runs 1.2x to 1.55x slower per token depending on how you measure (the bench, one T4, says 1.55x; the
  pilot's two GPUs say 1.35x and 1.18x). A dense model given that extra time sees that many more tokens, and 0.037 bpb per doubling of tokens
  turns the speed ratio into 0.009 to 0.0235 bpb. The MoE's net advantage then runs from +0.005 to -0.009, under the 0.006 bar the rule set
  before the run. So **the main run is dense.** Reading a result like this means asking *which resource is scarce*: here it is Kaggle hours,
  not tokens, so the equal-time column decides.
- **The balancer did its job.** 18-20% of the assignments overflowed in the first 20 steps (the bias starts at zero and a fresh router
  is unbalanced); by step 300 it was 0.2%, and at the end the busiest expert had 1.02-1.03x its fair share. No expert died.
- **What the pilot does not say.** It is one budget on one data set with nothing of the MoE tuned. A MoE might do better on web text (more
  facts to store), at a bigger budget, or with a faster dispatch (a 1.2x MoE would pass the bar). The decision is "not worth it for this model,
  this budget, this evidence", recorded in D-017, with the layer, tests and flag kept.

## Try it
```powershell
pytest tests/test_moe.py -v                      # the layer: reference check, drops, balancing, resume (3 s)
python scripts/model_summary.py configs/proxy.yaml model.d_model=384 model.n_head=6 model.n_kv_head=2 model.mlp=moe
python scripts/sweep.py configs/sweeps/p7a-moe-pilot.yaml --dry-run --set data.data_dir=D:/tinygpt_data
```
Watch the two MoE columns when you train one: `moe_max_load` should fall towards 1.0 and `moe_drop` towards 0.

## Questions to answer yourself
- Why is the bias allowed to change which experts run but not the gate weights? What would break if the gates used the biased scores?
- A token is dropped by expert 3 in training. Which parts of the layer's output still reach the residual stream?
- Why would a *softmax* router make the sign-of-load bias update harder to reason about than a sigmoid one?
- At what active-parameter count and token budget would you expect the MoE's 1.55x cost to pay for itself? What would you measure?
