# Phase 2: Data pipeline: what to learn

## What was built
`src/tinygpt/data/`: `sources.py` (txt/jsonl/parquet readers), `clean.py` (normalize, filters, exact dedup),
`minhash.py` (MinHash + LSH near-dedup), `shards.py` (parallel tokenize → uint16 shards),
`loader.py` (memmap, deterministic batches, prefetch). CLI: `scripts/prepare_data.py`.

## Key ideas
1. **Generators everywhere.** Documents stream through clean → dedup → tokenize → disk, so memory stays flat for any corpus size.
2. **Duplicates hurt.** They waste budget, encourage memorization and make validation loss lie (Lee et al., 2022).
   Exact dedup = a hash set. Near-dedup = MinHash: P[min-hash agrees] = Jaccard similarity; LSH banding turns
   "find similar pairs" from O(N²) into hash-table lookups. Pair similarity s is caught with probability 1-(1-s^8)^16.
3. **uint16 + memmap.** 2 bytes/token, and the OS pages data in only when touched. A 1B-token corpus is 2 GB.
4. **Packing + `<|eos|>`.** No padding tokens wasted; the model sees boundaries.
5. **Split by hash, not position.** Deterministic and leak-free.
6. **Batch = f(seed, step).** Resume = just start at the saved step. This is how long runs survive short Kaggle sessions.
7. **Pinned memory + non_blocking copies + a prefetch thread** overlap data movement with GPU compute.
   The loader does 3.3M tokens/s; a T4 trains at only ~50-100k, so data will never be the bottleneck.

## Try it
```powershell
pytest tests/test_data.py -v
python scripts/prepare_data.py --input D:/tinygpt_data/raw/TinyStories-train.txt --tokenizer D:/tinygpt_data/tokenizer/tok16k.json --out D:/tinygpt_data/sample --workers 4
python -c "import json;print(json.load(open('D:/tinygpt_data/sample/meta.json'))['train']['tokens'])"
```
