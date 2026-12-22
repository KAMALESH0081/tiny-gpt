# Phase 1: Byte-level BPE tokenizer: what to learn

## What was built
- `src/tinygpt/tokenizer/bpe.py`: pre-tokenizer, fast BPE trainer, encoder/decoder, special tokens, save/load, parallel batch encode
- `scripts/fetch_tinystories.py`, `scripts/train_tokenizer.py`
- `tests/test_tokenizer.py`: 19 tests, including a comparison with a slow textbook BPE

## Key ideas
1. **Byte-level base alphabet.** Ids 0-255 are raw bytes, so every string encodes. No `<unk>`.
2. **Regex pre-tokenization.** Merges never cross chunk boundaries (words, numbers, punctuation,
   whitespace), so tokens stay meaningful and "dog." / "dog!" share "dog".
3. **BPE training = repeat: find the most frequent adjacent pair, merge it into a new token.**
   The speed trick is counting *unique* chunks once (with frequencies), then updating pair counts
   incrementally: only words containing the merged pair change (inverted index + lazy max-heap).
   Result: 16k merges over 100 MB in 26 s in pure Python.
4. **Encoding replays merges by rank**: always merge the pair learned earliest. This equals applying
   merges in training order (tested), but only scans the chunk.
5. **Id layout matters**: bytes, merges, then specials. The model's embedding table has exactly
   `vocab_size` rows, chosen as a multiple of 64 for GPU-friendly shapes.
6. **Compression is the quality metric**: 4.19 bytes/token means a 1B-token run sees ~4.2 GB of
   text. Phase 6 will compare 8k/16k/32k in bits-per-byte.

## Try it
```powershell
pytest tests/test_tokenizer.py -v
python scripts/train_tokenizer.py --input D:/tinygpt_data/raw/TinyStories-train.txt --vocab-size 4096 --out D:/tinygpt_data/tokenizer/tok4k.json --eval-input D:/tinygpt_data/raw/TinyStories-valid.txt
```
Look at `tok.vocab[300:330]` to see what the first merges learned, and compare 4k vs 16k compression.
