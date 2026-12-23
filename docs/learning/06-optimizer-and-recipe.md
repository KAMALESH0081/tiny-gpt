# Phase 6: Optimizer and recipe ablations: what to learn

## What was built
- `src/tinygpt/optim/muon.py` (Muon + Newton-Schulz), `optim/base.py` (shared optimizer plumbing),
  `optim/build.py` (which parameters get Muon, which get AdamW), the LR-schedule shapes in `optim/schedules.py`.
- Recipe flags: `model.mlp=relu2`, `model.logit_softcap`, `model.head_zero_init` (with `tie_embeddings=false`),
  `optim.decay_shape`, `train.snapshot_steps`. z-loss already existed.
- The experiment machine: `src/tinygpt/sweep/` (spec -> runs -> results -> tables), `scripts/sweep.py`,
  `scripts/sweep_report.py`, `configs/proxy.yaml` (a 3.7M-parameter proxy) and `configs/sweeps/*.yaml`,
  one file per experiment. `notebooks/kaggle_sweep/` runs a sweep on both T4s, one run per GPU.
- Tests: `tests/test_muon.py` (27), `tests/test_recipe.py` (18), `tests/test_sweep.py` (13), plus 3 GPU tests.

## Key ideas
1. **Muon = "SGD with momentum, but make the update a well-conditioned matrix".** For a weight matrix W the gradient
   G has a few huge singular values and many tiny ones, so plain momentum mostly pushes along a handful of directions.
   Muon replaces the momentum matrix M = U S V^T by its **orthogonal polar factor** U V^T (all singular values set to 1):
   every direction the matrix can move in gets an equal step. (Jordan et al. 2024; Bernstein & Newhouse 2024 explain it
   as steepest descent under the spectral norm.) AdamW does a per-*entry* normalisation instead; Muon normalises the
   whole *matrix*, which is why it only applies to 2-D hidden weights. Embeddings, the output head and norm gains stay on
   AdamW (they are lookup tables or vectors, not linear maps between activations).
2. **Newton-Schulz instead of an SVD.** An SVD per matrix per step would be slow and awkward on a GPU. The iteration
   X <- aX + b(XX^T)X + c(XX^T)^2 X pushes every singular value towards 1 using only matrix multiplies, which a tensor
   core does at full speed. The textbook coefficients (1.5, -0.5, 0) converge to the exact polar factor but need ~15 steps
   (measured: relative error 4e-1 after 5, 9e-3 after 10, 4e-8 after 15). Jordan's quintic coefficients (3.4445, -4.7750,
   2.0315) are tuned to *not* converge: in 5 steps every singular value lands in a band **[0.68, 1.13]** (measured on
   384x128 Gaussian matrices, 20 draws), 0.14-0.22 away from the exact factor in relative terms. For a learning
   algorithm that rough orthogonalisation is enough, and it costs half the matrix multiplies (5 quintic steps of 3
   multiplies = 15, against 15 cubic steps of 2 = 30).
3. **A caveat we measured: square matrices.** Gaussian *square* matrices (our attention projections, 128x128) have a few
   singular values near zero, and 5 quintic steps cannot lift them (over 20 draws the smallest ended anywhere from 0.004
   to 0.06; with 8 steps all reached the band). Rectangular matrices (our 3:1 MLP weights) are fine. `optim.muon_ns_steps`
   is a flag, so "does a square matrix need more steps?" is a one-line ablation.
4. **Low precision is fine for the iteration.** The input is first divided by its Frobenius norm, so the numbers stay
   in [-1, 1]. fp16 (10 mantissa bits) matches the fp32 result to cosine 0.999994, bf16 (7 bits) to 0.99965, and a T4 has
   fp16 but no bf16 tensor cores, so `optim.muon_ns_dtype=fp16` is the right choice there. Our Muon also matches
   `torch.optim.Muon` (used only as a test oracle) to ~1.5% of the update size.
5. **The scale of the update decides whether the learning rate transfers across widths.** Muon's update has a
   fixed size per matrix, so how it is multiplied by the learning rate matters. `muon_scale=spectral` uses
   sqrt(max(1, rows/cols)) (the "spectral condition" of Yang, Simon & Bernstein 2023: an update of that size changes
   the layer's output by an amount that does not depend on width), `rms` uses 0.2*sqrt(max(rows, cols)) (Moonlight, Liu et
   al. 2025: match AdamW's typical per-entry update so you can reuse AdamW's learning rate). The width-transfer sweep
   tests which one actually transfers.
6. **WSD turns one run into many.** Warmup-Stable-Decay keeps the learning rate constant until the last 20% of training.
   A snapshot taken at the end of the stable phase can be continued with *any* decay length or shape, so one stable run
   plus several short decay branches replaces one full cosine run per budget. The test suite proves a branch equals a
   straight run bit for bit. Cosine has to know its end in advance, so it cannot do this.
7. **Small-model tricks, each with a reason.** *Logit soft-capping* (cap * tanh(logits / cap)) bounds the logits so one
   token cannot dominate early; *z-loss* penalises log Z^2 so the softmax normaliser stays near 1 (PaLM); *ReLU^2* is the
   Primer MLP with two matrices instead of three (hidden width 4d gives the same parameter count as SwiGLU at 8d/3);
   an *untied zero-initialised head* starts with logits exactly 0 (loss = ln V) as in muP's "zero readout".
8. **Width transfer and muP.** Under standard parametrisation the best AdamW learning rate falls as the model gets wider
   (about 1/width for hidden matrices); that is why every new size needs a new sweep. muP rescales initialisation and
   per-layer learning rates so one sweep on a small proxy transfers. We do not implement muP; we *measure* the best
   learning rate at three widths and fit how it moves, for AdamW and for Muon.
9. **Noise floor first.** Two runs that differ only in the random seed end at slightly different loss. Before comparing
   any two recipes we train the same config with several seeds and take their spread (sigma). A recipe only counts as
   better if it wins by clearly more than ~2 sigma (and the result table shows the spread). Without this, a sweep
   mostly measures luck.
10. **Equal tokens and equal time are different questions.** Muon costs more per step than AdamW, so "better at 60M
   tokens" and "better in 10 minutes" can disagree. The tables report both; for the equal-time column the more expensive
   variant is re-run with fewer tokens (its schedule must see its own end, so it cannot just be cut short).
11. **Bits-per-byte for tokenizer ablations.** A model with a bigger vocabulary has a *different* loss per token for
   reasons that have nothing to do with quality (each token carries more text), so the comparison is val loss / ln 2 /
   bytes-per-token, on identical validation text, with the same amount of training text. On TinyStories the three
   vocabularies compress almost identically (measured on the validation set: 4.14, 4.18 and 4.18 bytes per token for
   8k, 16k and 32k), so what changes is the size of the embedding and softmax, not the data.

## Try it
```powershell
pytest tests/test_muon.py tests/test_recipe.py tests/test_sweep.py -v
python scripts/show_config.py configs/proxy.yaml optim.name=muon           # the proxy with Muon
python scripts/sweep.py configs/sweeps/p6a-adamw.yaml --dry-run --set data.data_dir=D:/tinygpt_data
python scripts/sweep.py configs/sweeps/p6-cpu-smoke.yaml --out D:/tinygpt_data/sweeps --set data.data_dir=D:/tinygpt_data
python scripts/sweep_report.py D:/tinygpt_data/sweeps/p6-cpu-smoke --sort
```
On Kaggle: `notebooks/kaggle_sweep/sweep_kaggle.py` (edit `SWEEPS` and `MAX_MINUTES`, the budget of the whole session; push,
download the output, then run `sweep_report.py` on it, with `--rows optim.lr --cols model.d_model` or
`--optimum optim.lr --by model.d_model`; several sweep folders can be given at once and are pooled). With the raw results
of this phase in `D:\tinygpt_data\kaggle_out\` (not in git):
```powershell
python scripts/sweep_report.py D:/tinygpt_data/kaggle_out/p6a/sweeps/p6a-adamw --optimum optim.lr --by model.d_model
python scripts/sweep_report.py D:/tinygpt_data/kaggle_out/p6d/sweeps/p6d1-tokenizer --rows optim.muon_lr --cols model.vocab_size
```
The first prints AdamW's best learning rate per width and the fitted exponent (-1.55); the second the tokenizer table.

## What the measurements showed (Kaggle 2×T4, 2026-12-22 to 12-23)
114 runs in 6.5 hours of Kaggle session time (two runs at once, one per T4): a 3.7M-parameter proxy for the sweeps (4 to 8 minutes a run), then the 19M model to check that the
proxy told the truth. All numbers are in [EXPERIMENTS.md](../EXPERIMENTS.md); the decisions are D-014 to D-016.

| Question | Answer | What to take from it |
|---|---|---|
| How noisy is one run? | sigma = 0.003 bpb (eight runs of one config, different seeds) | a difference under ~0.006 is not a result until it has more seeds |
| Muon or AdamW? | Muon wins at every width: -0.027 bpb on the proxy, -0.016 on the 19M model (100M tokens), for a 3% slower step | worth about 1.3-1.5x fewer tokens for the same loss; the factor shrank from 1.5x (50M tokens) to 1.3x (100M) |
| Does the best learning rate move with width? | AdamW: it falls 5x from width 128 to 256. Muon: it stays near 0.007 (0.0082 / 0.0075 / 0.0064) | tune Muon once on a tiny model and reuse it; AdamW needs a sweep per size |
| Batch size | 32k tokens per step is best for a 50M-token run; 64k costs 0.009, 128k 0.034, 256k 0.114 | past the critical batch size more samples per step are wasted; the critical size grows as the loss falls |
| Cosine or WSD? | equal within 0.005; the decay phase is worth about 0.06 bpb; one stable run plus short decay branches did three budgets for 115M tokens against 175M | WSD buys flexibility for free |
| The small-model tricks | soft-cap, z-loss, ReLU^2, untied head, zero-init head: all inside the noise; the soft-cap costs 15% speed | they are stability tools and nothing here was unstable; an unmeasured trick is clutter |
| Vocabulary size | 8k = 16k = 32k in bits-per-byte on TinyStories; 32k is 19% slower, 8k 31% faster | the size changes the cost of the softmax, not what the model learns here; a TinyStories-only answer |

Four things worth remembering:
1. **A result is a number and how noisy it is.** Only 5 of the 17 proxy variants differ from the reference by more than 2
   standard errors; the rest looked like "+0.003" or "-0.002" on a single run and mean nothing. That is why the noise floor
   was measured before anything else.
2. **Compare speeds only within one kernel, on one GPU.** The cross-kernel Muon/AdamW speed ratio was 0.90x; run side by side
   on the same GPUs it was 0.97x. The two Kaggle GPUs also differ by 10%, so Stage D ran each optimizer once on each GPU.
3. **Tune every variant, and make the grid bracket the optimum.** Muon's learning rate sat on the lowest grid point at widths
   256 and 384 in the first Muon stage, so it needed a second stage; had we stopped there we would have called the
   optimum "0.01 or lower" and never learned that it does not move with width.
4. **A proxy ranks well and extrapolates badly.** Muon beat AdamW on the proxy and on the 19M model, and the rate carried
   over, but the *size* of the gain changed (-0.027 against -0.016 bpb) and was falling with the token budget. The proxy
   was TinyStories only, so the learning rate, the batch size and the vocabulary have to be checked again on Phase 8's mix.

The gap between the two optimizers over the course of one 19M run is worth a look (Muon minus AdamW, validation bpb at 20 /
40 / 60 / 80 / 100% of training): **-0.048, -0.027, -0.017, -0.009, -0.016**. Muon is far ahead early, AdamW catches up
while the learning rate is constant, and the final decay (worth 0.060 bpb to Muon and 0.053 to AdamW) opens the gap again.
Comparing two optimizers at a single point of the curve, in the middle of the stable phase, would have said "almost no
difference"; the end of the decay says the opposite. Compare at the end of a complete schedule.

## Questions to answer before Phase 7
- Why does Muon only apply to 2-D matrices, and what would go wrong if it were applied to the embedding table?
- Why did the best learning rate stay put across widths with the *spectral* scale but fall with width under the *rms*
  scale? (Hint: the rms rule contains sqrt(width).)
- If a variant is 15% slower per step and ties at equal tokens, who wins at equal time, and by roughly how much (use 0.036
  bpb per doubling of tokens)?
- The vocabulary comparison tied on TinyStories. Name two properties of the Phase 8 data that could break the tie.
