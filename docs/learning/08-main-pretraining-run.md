# Phase 8: The main pre-training run: what to learn

## What was built
- **Data:** `scripts/prepare_data.py` tokenized one FineWeb-Edu parquet file and the full TinyStories file with a new tokenizer;
  `scripts/sample_text.py` made the tokenizer's training sample; `src/tinygpt/data/mix.py` and `scripts/mix_shards.py` joined the two
  sources into one dataset with a validation set per source; the trainer now logs `val_bpb_<source>` for each source, and its headline
  `val_bpb` is their average weighted by the bytes of the validation sets.
- **A new tokenizer** (`tok16k_mix.json`, 16,384 tokens) trained on 50 MB of stories plus 100 MB of web text.
- **The run:** `configs/main.yaml` (the recipe as one file), `notebooks/kaggle/train_kaggle.py` (one Kaggle session at a time, resuming).
- **The figure:** `scripts/plot_run.py` draws the training loss and the per-source validation curves from a run's `metrics.csv`
  (`pip install -e ".[plots]"` for matplotlib, which nothing in the library imports).
- **Fixes found on the way:** the parquet reader held the whole file in RAM (`pre_buffer=False`, one line plus a test); and, after the run,
  the headline validation number of a mix, which had measured only the stories (key idea 9).
- Tests: `tests/test_mix.py` (3, one of them exact on the headline formula) and a parquet-reading test. The model code did not change:
  Phase 8 is data and operations.

## Key ideas
1. **The data decides what the model can become.** TinyStories is synthetic, simple children's stories (a 19M model can write them
   almost perfectly); FineWeb-Edu is educational web text filtered by a classifier (Penedo et al. 2024: much harder, full of facts and
   rare words). A 19M-parameter model cannot hold the web's facts, so its web loss stays high while its story loss gets close to the floor.
   The mix is a choice about *what to be good at*: 33% stories, 67% web by tokens.
2. **Train the tokenizer on the data you will use.** The TinyStories tokenizer needs 17.3% more tokens for web text than the new one
   (3.509 against 4.244 bytes per token), so a model with a fixed 1,024-token context would see 17% less text per window and pay 17%
   more compute per byte. The new one costs the stories 1.3% more tokens. Compression is the first thing a tokenizer buys, and it is
   free to measure: encode held-out text, divide bytes by tokens.
3. **Bits per byte, per source.** Loss per token is not comparable across tokenizers or sources (a token of web text carries a different amount
   of text than a token of a story). Dividing by the bytes each token stands for (`val_loss / ln 2 / bytes_per_token`, with each source's
   own bytes per token) gives a number you can compare: the stories' bpb and the web's bpb differ because the *texts* differ in
   predictability. Read the two curves separately; the mix average (each source weighted by the bytes of its validation set) moves with
   the mix and says little by itself.
4. **How the mix is sampled.** All shards are one pool and a window is drawn with probability proportional to the shard's length, so the token share
   is the sampling share, with no bookkeeping. The data order is a pure function of (seed, step), which is also why a run can resume exactly.
5. **Over-training on purpose.** Chinchilla's rule of thumb (Hoffmann et al. 2022) says about 20 tokens per parameter minimizes the loss for a
   fixed *training* compute. Our 1.0B tokens for 18.9M parameters is 53 per parameter. A smaller model trained longer costs less to *use*,
   and we will use it for the next four phases; the Chinchilla optimum is for someone who trains once and does not care what inference costs.
6. **Extrapolating a recipe, and guarding against it.** The learning rates were tuned at 32k tokens per step on 25M-100M tokens of stories; the main
   run uses 65k tokens per step on 1B tokens of a mix. The fitted rule (best Muon rate grows as batch^0.33) says to raise it by about 25%; the run takes
   a smaller step (0.008) because the loss is nearly flat there. And because a Kaggle kernel shows no log while it runs, the first session is a
   20-minute check: a wrong rate costs 20 minutes, not the whole run.
7. **A run is a sequence of sessions.** A free GPU session is short; the trainer writes `last.pt` (model, optimizer, loss scaler, step), the
   next session attaches the previous output and continues. It continues *exactly* (a test checks that a resumed run equals an uninterrupted one
   bit for bit) because nothing about the data order or the schedule depends on how many sessions it took.
8. **Engineering on a small laptop is part of the job.** Two failures cost an hour here and teach more than a hundred clean runs: pyarrow's
   default `pre_buffer` kept 2 GB of text in RAM (diagnosed by bisecting: reader only, reader + cleaning, then the option), and the system drive was full,
   which stops Windows from growing its page file and made everything look like a memory leak. Measure before theorizing, and check the disk first.
9. **A metric can be wrong and look plausible; the defence is an invariant.** The headline `val_bpb` of this run was meant to be the whole
   mix's. It came out *lower than both* sources' own numbers, and an average cannot be lower than its parts. That was the clue: the
   evaluation reads the combined validation set from the front, took its first 1.6M tokens, and the stories' file is first, so it measured
   only stories, divided by the wrong bytes per token. A toy test existed, but it only asked for "within 20% of the sources", which the bug
   satisfied. Now the headline is computed from the per-source numbers and the test checks the exact formula (it fails on the old code; I
   checked by switching the old code back on). Test the *definition* with an exact comparison, and look for invariants (an average lies
   between its parts; training loss is close to validation loss when each token is seen about once) in every table before believing it.

## Results

![Main run: training loss and validation bits per byte](../img/phase8-main-run.png)

The run took 1,000,079,360 tokens in two Kaggle sessions (2.31 h of kernel time; 3.03 h of the 6 h that were approved, counting the benchmark
and the MoE pilot). Full numbers: docs/EXPERIMENTS.md, "Phase 8".

| Validation bits per byte | TinyStories | FineWeb-Edu |
|---|---|---|
| At the end (step 15,260) | **0.5329** | **1.1620** |
| At step 12,000, just before the decay | 0.6107 | 1.2639 |
| Gained in the decay | -0.0778 (-12.7%) | -0.1019 (-8.1%) |

How to read the figure. The left panel is the training loss in nats per token, each point the average of 50 steps: a fast fall in the first
100M tokens, a long plateau that creeps from 3.2 down to 3.0, and a second fall when the learning rate decays (the dashed line, 80% of the run). The right panel
is the validation bits per byte of each source on its own fixed set. The orange line is far above the blue one: web text is much harder to
predict than children's stories (the first question below asks how you would check that this, and not a broken model, is the reason).
Both fall together when the decay starts.

What to take away.
1. **The decay is where the loss goes.** From step 4,000 to 12,000 at the peak rate the stories gained 0.0185 and the web text 0.0316; the
   last 3,260 steps (the decay and the 208 steps before it) gained 0.0778 and 0.1019. A high rate keeps the weights bouncing around the floor of the valley; lowering it
   lets them settle (WSD, Hu et al. 2024; the effect and the branching trick are in D-016). The snapshot at step 12,208 is the plateau's
   end, so a different decay (another length, another data mix) can be run from it without redoing the first 80%.
2. **Not data-starved, capacity-starved.** Training loss (2.78, last ten logs) and validation loss (2.775) agree, so nothing was memorized.
   And the stories-only run of Phase 4 reached 0.486 on the same documents with 380M story tokens, against 0.533 here with 327M story tokens
   and a better optimizer: sharing 19M parameters with web text seems to cost the stories about 10%. More tokens would not fix that; a
   bigger model would. (Two recipes, one seed each: an estimate, not a controlled test.)
3. **Loss per byte is not knowledge.** The web samples below read like web pages and say wrong things. A 19M model learns the shape of
   language long before it can store facts, and a bits-per-byte number of 1.16 does not tell you which of the two you are looking at.

### Samples

Fixed prompts, temperature 0.8, top-p 0.95, seed 0, 150 new tokens, one sample per prompt, nothing picked (`scripts/generate.py`). The final
checkpoint (step 15,260) first; then the snapshot from the end of the plateau (step 12,208) on the same web prompt and seed.

**Once upon a time, there was a little girl named Lily.**

```text
She had a big, deep dream about going to the library. One day, she woke up and saw the librarian watching her talk. The librarian smiled and said, "Hello, Lily! You are so big and heavy. Do you want to come to my house for a trip with me?"
Lily was so excited that she couldn't help but smile. She said, "Yes, please!" and hugged the librarian. The librarian smiled back and said, "You're very lucky to have a big, deep dream to go to the library. Have a great day!"
Lily and the librarian went to the library together and had so much fun. When it was time for Lily to go home, she said goodbye to
```

**One day, a small dog found a big red ball in the park.**

```text
The dog wanted to play with the ball, but it was not nice. The dog did not care about the ball, and the ball was too small for the dog to play with.
The dog had an idea. It would use its nose to play with the ball. The dog thought about it and decided to be kind. The dog played with the ball and the dog's nose. They played all day long, and the dog's nose helped the dog and the ball play together.
The dog and the ball were happy, and the dog learned to be nice to others. The dog and the ball played together all the time, and they became the best of friends.
```

**The water cycle describes how water moves**

```text
through the atmosphere to the ocean. The water cycle has a magnetic field that fills the ocean. You can even see how the water cycle changes with water.
This is where the team is headed to the world of water. The planet is where the water cycle makes its journey into the depths of the Earth. The water cycle is what you do in the ocean and the water cycle is what you do in the ocean.
```

**The Roman Empire was**

```text
an important time of the city's formation. A favorite tourist destination in the Roman Empire was the Tertiary Temple. The Oryo Temple was one of the oldest and most highly admired Roman towns. The oldest temple in the city was the Saxons, which used to be the residence of an old city woman. The complex can be found in the Museum of Modern History.
The Tertiary Temple is located in the Roman Temple Temple in the northwestern Roman Empire, located at the southern end of the Roman Empire. The Roman Temple is situated at the southern end of the Roman Empire. It was used to protect the Roman public's property.
The Roman Empire, commonly known as the Roman Empire, was one of the most important
```

**Photosynthesis is the process by which**

```text
a plant is made. It is one of the most important elements in plants, the plant shoots and plants are most important components of plant life. The plant can also take advantage of other elements in plants and they can be used to keep the plant from becoming too plant-treated.
The plant is a highly diverse plant that relies on seeds and stems to be able to grow high-quality, healthy plants.
In contrast, the plant can be used to make its own food that is more nutritious than other plants.
Life is influenced by the seasons, the plant can survive at any time.
Related: Water Gardening: The Cruiser Who Sits Tubes in India
Termites: T
```

The snapshot at step 12,208 on the same web prompt and seed (the model before the decay):

**The water cycle describes how water moves**

```text
within the body of the body and is more important for the body.
Gallows and bottles are the major water noodles, where they provide a variety of nutrients, and provide energy. They help people in their water life. It is important to be aware of the water cycle.
For food and water.
Either of these foods are beneficial for the health of the body. They can help the body get better and healthier.
Some foods are also beneficial for the brain. Many food products are beneficial for the body.
Caffeine also helps the body fight bad cholesterol. It is also important for the heart. Some drugs, which can help fight bad cholesterol, can help prevent bad cholesterol.
- Lemon
```

## Try it
```powershell
pip install -e ".[plots]"                                            # matplotlib, only for the figure
python scripts/plot_run.py D:/tinygpt_data/runs/main --out docs/img/phase8-main-run.png --title "Main run" # the figure above
python scripts/generate.py D:/tinygpt_data/runs/main/last.pt --tokenizer D:/tinygpt_data/tokenizer/tok16k_mix.json --prompt "The water cycle describes how water moves" --seed 0
pytest tests/test_mix.py tests/test_data.py -v                       # the mix tool and the parquet reader
python scripts/show_config.py configs/main.yaml                      # the whole recipe, resolved
python scripts/mix_shards.py --out D:/tinygpt_data/mix16k --source tinystories=D:/tinygpt_data/mix_ts --source fineweb_edu=D:/tinygpt_data/mix_web
# a 6-step CPU check on the real mix (what was run before spending any GPU time):
python scripts/train.py configs/main.yaml train.device=cpu train.compile=false train.precision=fp32 train.micro_batch_size=2 train.grad_accum_steps=1 train.max_steps=6 train.log_interval=1 train.eval_interval=3 train.eval_steps=2 optim.muon_ns_dtype=fp32 train.run_name=cpu-check train.out_dir=D:/tinygpt_data/runs data.data_dir=D:/tinygpt_data
```
On Kaggle: edit `MAX_MINUTES` in `notebooks/kaggle/train_kaggle.py`, `kaggle kernels push -p notebooks/kaggle`, wait for COMPLETE, push again to continue.

## Questions to answer yourself
- The web validation bpb is far above the stories'. Is the model failing on web text, or is web text simply less predictable? How would you tell?
- If you raised the share of stories to 60%, what would happen to each source's validation curve, and to the mix average?
- The decay gave three to four times the gain of the 8,000 plateau steps before it. How would you find out how much of the plateau's loss is
  "noise from a high rate" without a new full run? (Hint: the snapshot.)
- Design a stories-only control that tells you what the web text cost the stories. Which differences between this run and Phase 4's
  (optimizer, tokenizer, passes over the data) would you hold fixed, and how many GPU hours would it take?
- Why must the tokenizer's fingerprint be stored with the shards, and what would happen if a run mixed shards from two tokenizers?
- A session ends at step 2,812 of 15,260. Name three things that must be in `last.pt` for the next session to be identical to a run that never stopped.
