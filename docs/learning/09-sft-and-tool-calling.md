# Phase 9: Supervised fine-tuning and tool calling: what to learn

## What was built
- **Tools as real code** (`src/tinygpt/agent/tools.py`, `facts.py`): a calculator, a unit converter, a date tool and a search stub over 165
  real facts. A tool call is JSON text; `parse_call` and `check_call` accept or reject it; `run_tool` runs it.
- **A chat format** (`src/tinygpt/posttrain/chat.py`): role tokens, tool-call and tool-result turns, and the loss mask.
- **Data** (`synth.py`, `real_data.py`, `sft_data.py`, `scripts/prepare_sft.py`, `scripts/fetch_sft_data.py`): 26,859 generated tool
  dialogues, 7,993 story requests built from TinyStoriesInstruct, 2,260 SmolTalk everyday conversations; two frozen evaluation sets, one
  of them held out by construction. `sft16k` on disk and as a private Kaggle dataset.
- **Packing** (`packing.py` plus changes to the model, the loss, RoPE and the trainer): many short conversations per row, isolated from each
  other, and a loss that is the mean over trained tokens, also across accumulation steps and GPUs.
- **Evaluation** (`src/tinygpt/eval/tool_eval.py`, `scripts/eval_sft.py`): bits per byte on four sets and turn-level tool accuracy.
- **Two Kaggle sweeps** (`configs/sweeps/p9-sft-lr.yaml`, `p9b-sft-lr.yaml`, `notebooks/kaggle_sft/`): six complete SFT runs, 0.65 session hours.
- Tests: 368 passed in the full suite before the runs (about 150 of them new in this phase; 9 GPU tests skipped on the laptop).

## Key ideas
1. **SFT does not teach knowledge; it teaches a format and a habit.** The base model could already write fluent text and had no idea that
   `<|user|>` means someone is asking or that a reply is expected. After 8.7k rows it calls tools in the right JSON shape 99% to 100% of the
   time on wordings it has seen. The skill is small and cheap to teach; whether the *knowledge* behind it exists is a pretraining question.
2. **Train only on what the assistant says** (InstructGPT, Ouyang et al. 2022). The loss mask removes the system prompt, the user's turns and
   the tool results. If the model were trained on the tool result it would learn to guess tool outputs instead of calling the tool. The
   `<|assistant|>` token is also not trained: code inserts it at inference, so there is nothing to predict.
3. **Build the conversation from tokens, not from a string.** Message text goes through the tokenizer; the control tokens are put in
   by code. A user who types `<|assistant|>` into a chat box gets ordinary text tokens, not a role switch. Test it: a test builds a message
   containing the control strings and checks that no control token appears.
4. **Packing is a correctness problem, not just a speed trick.** One conversation per row is 77% padding here (23.0% of slots filled);
   packed rows are 97.9% full. But a naive pack lets conversation B attend to conversation A, which the model would never see at inference.
   Isolation needs three changes together: a block-diagonal causal mask, position ids that restart in every conversation (so RoPE sees
   the same offsets it would alone), and a loss that does not mix the segments. The test that matters: logits of a packed row equal the
   logits of each conversation run alone.
5. **Average over tokens, not over batches** (token-weighted accumulation). When micro-batches have different numbers of trained tokens,
   the mean of their means is a different gradient from the big-batch mean. Weight each micro-batch by its share of the step's trained
   targets (across all GPUs too) and the step does not depend on how it is split.
6. **Evaluate behaviour, not just loss.** Loss on assistant text fell from about 2.6 bits per byte to 0.013 on the tool dialogues, which
   says little about whether the call is right. The turn-level metrics ask: did it call a tool when it should, is the JSON valid, are the
   arguments right (judged by running the tool, so `3+4` and `3 + 4` both count), and does the answer report the result?
7. **A held-out set is the only way to tell memorising from learning.** Seen wordings: 99% right arguments. Unseen wordings: 67%. The gap is
   the lesson. The generator has a finite list of phrasings; a model that matches them is not yet a model that understands "raised to the
   power" means `**`. More phrasing variety in the data, or RL against a verifier (Phase 10), is the way to close it.
8. **Exactness through one forward pass.** With the gold history fed in, greedy decoding writes the gold turn if and only if the argmax at each
   position of the turn is the gold token. So one teacher-forced pass finds every perfectly written turn, and only the others need to be
   generated. This made the whole evaluation fast; a test checks it against real generation.
9. **The sweep is the run.** Each learning-rate trial was a full SFT run, so the best one was the model: nothing trained twice, and a
   six-run table of what the rate does. Result: the language skills (stories, chat) fall steadily as the rate rises; the tool skills do
   not change within noise. The lowest rate that still learns the format is the safe choice.
10. **Watch the held-out curve, not only the training curve.** Held-out bits per byte was lowest at the end of epoch 1 and rose after, while
    the in-distribution one kept falling: the extra epochs fit the generator, not the task. A cue for early stopping and for more data.

## Read these (in this order)
`posttrain/chat.py` (the template) -> `tests/test_chat.py` -> `posttrain/packing.py` and `model/rope.py` (segment positions) ->
`tests/test_sft_model.py` (packed = separate) -> `eval/tool_eval.py` -> `docs/EXPERIMENTS.md`, Phase 9.

## Papers
Ouyang et al. 2022, *Training language models to follow instructions with human feedback* (the SFT stage and masking); Eldan & Li 2023,
*TinyStories* (the base data, and TinyStoriesInstruct); Allal et al. 2025, *SmolLM2/SmolTalk* (the chat data); Schick et al. 2023, *Toolformer*
(tool calls as text); Krell et al. 2021, *Efficient sequence packing without cross-contamination*.

## Try it
```
python scripts/prepare_sft.py                                  # rebuild the data (25 s)
python scripts/eval_sft.py D:/tinygpt_data/runs/sft/last.pt --limit 50   # numbers for the chosen model
python scripts/sweep.py configs/sweeps/p9b-sft-lr.yaml --dry-run         # what the second sweep ran
```
