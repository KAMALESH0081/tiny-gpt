# Phase 12: write-up and release

## What was built
- README results section: a demo GIF, two new charts, short ablation and speed tables.
- `docs/MODEL_CARD.md`, used on Kaggle and Hugging Face.
- `scripts/export_release.py` (weights-only bundle), `scripts/plot_results.py` (charts), `scripts/make_demo_gif.py` (GIF).

## How to run it
```bash
python scripts/export_release.py D:/tinygpt_data/runs/grpo/last.pt D:/tinygpt_data/sft16k/tokenizer.json --out D:/tinygpt_data/release
python scripts/plot_results.py
python scripts/make_demo_gif.py D:/tinygpt_data/release
```

## What to learn from it
- **A training checkpoint is not a release.** Two thirds of it was optimizer state, and its config held machine paths. Export only
  what inference needs, then load the exported files and nothing else to prove they are enough.
- **Licences follow the data.** Each training set has its own; the card lists them next to the weights' licence.
- **Say what fails.** The card gives the number for wrong tool calls on new wordings and for calls made when text was right.
  A reader finds these within minutes, so they should find them on the card first.
