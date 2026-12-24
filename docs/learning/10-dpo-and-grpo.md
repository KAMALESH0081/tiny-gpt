# Phase 10: DPO and GRPO (study note)

## What we built
Two ways to push the SFT model toward "the tool call is right" without writing more labelled data, both from scratch
(`src/tinygpt/posttrain/rl.py`, `rewards.py`, `rollout.py`, `rl_prompts.py`; scripts `build_prefs.py`, `train_dpo.py`, `train_grpo.py`).
The model samples answers, a program scores them, and the model learns from the scores.

- **The reward is a program, not a model.** A call earns 0.2 for valid JSON, 0.2 for the right tool name and 0.6 if running it gives the gold
  result; an answer earns 1 if it reports the result. No learned judge: nothing to fool, nothing to train.
- **Turn-level rollouts.** The model writes one turn after a gold history. Cheap, and the reward is exact; the price is that the model
  never sees the consequences of its own earlier mistakes (that is Phase 11's whole-conversation test).
- **DPO** (Rafailov et al. 2023): from 8 samples per prompt keep the best and the worst (reward gap at least 0.3) as a pair; train so the
  policy's log-probability ratio to a frozen reference rises for the best and falls for the worst. Loss: -log sigmoid(beta * (margin)).
- **GRPO** (DeepSeekMath, Shao et al. 2024): sample a group of 8 for one prompt, standardise the rewards inside the group (the
  advantage), and raise the log-probability of each sample in proportion to its advantage; a KL penalty to the start model keeps it close.
  No value network: the group mean is the baseline.

## What we saw
1. **Look at where learning is possible first.** The probe showed ordinary tool turns at 99.9% reward: both methods would have nothing to
   learn there. The only room was after a story (17% of groups with any spread). RL learns from *disagreement among samples*.
2. **DPO can win the game and lose the model.** In run 1 the held-out pair accuracy was 97% while the model's valid calls fell from 100% to
   17.6%. The loss only rewards a bigger gap between two likelihoods; lowering both counts as success. An anchor term on the good answer
   (RPO), a larger beta and a 3x to 10x smaller learning rate fixed it. Always check the *model*, not the DPO accuracy.
3. **GRPO is gentler.** The group baseline plus the KL term keep the policy near the start; reward 0.941 -> 0.983 in 200 steps, the
   fraction of informative groups shrinking from 19% to 8% as the easy failures got fixed.
4. **A reward shapes what the model leans on.** Calls are rewarded, plain replies mostly are not, so the model calls more often on
   unfamiliar wordings. Fixing the failure in one place moved a different one (correct plain replies fell). The remedy is more reward
   coverage (reply prompts), not more training.
5. **RL does not teach new wordings.** The gap between seen and new wordings stays 25 to 30 points. Data variety is the lever (see the v2 plan).
6. **A bug that only exists on the GPU.** Rewards were CPU floats and the model was on the GPU; the laptop test could not see it. A cheap
   GPU smoke step belongs at the start of any Kaggle launcher.

## Numbers
Tables, curves and the failed first run: docs/EXPERIMENTS.md, Phase 10; decisions D-025 and D-026. In short: correct calls after a story
86.6% -> 95.3% (GRPO, seen wordings), 50.6% -> 64.9% (new wordings), about 1.7 Kaggle session hours.

## To explore next
- Add reply prompts with reward for a correct plain answer, then re-run GRPO and watch the "call more often" cost.
- Ablate DPO's three changes (anchor, beta, rate) one at a time.
- Iterate: build new pairs from the GRPO model and repeat (on-policy DPO).
- Turn-level vs whole-conversation reward: let the model act on its own history (Phase 11 measures it first).
