"""Tokenizer tests: correctness first, including a naive reference to check the fast trainer."""

from __future__ import annotations

import itertools
import random
import re
from collections import Counter

import pytest

from tinygpt.tokenizer import PRETOKEN_PATTERN, SPECIAL_TOKENS, BPETokenizer, train_bpe
from tinygpt.tokenizer.bpe import _merge_pair

CORPUS = [
    "the quick brown fox jumps over the lazy dog. " * 20,
    "Once upon a time, there was a little girl named Lily. She loved to play! " * 20,
    "def add(a, b):\n    return a + b  # 12345 + 678\n" * 10,
    "naïve café déjà vu — 你好，世界 🙂 emoji 🚀\n" * 10,
]
VOCAB = 256 + 60 + len(SPECIAL_TOKENS)


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    return BPETokenizer.train(CORPUS, vocab_size=VOCAB)


def random_text(rng: random.Random, n: int) -> str:
    # Mix of ascii, whitespace, punctuation, digits, accents, CJK, emoji, underscores, CRLF.
    alphabet = "abcXYZ  \t\n\r_.,!?'\"-0123456789éüñ你好🙂🚀<>|"
    return "".join(rng.choice(alphabet) for _ in range(n))


# ---- pre-tokenizer ----------------------------------------------------------------------


def test_pretokenizer_is_lossless():
    pat = re.compile(PRETOKEN_PATTERN)
    rng = random.Random(0)
    for _ in range(200):
        s = random_text(rng, rng.randint(0, 80))
        assert "".join(pat.findall(s)) == s  # every character belongs to exactly one chunk


def test_pretokenizer_splits_sensibly():
    pat = re.compile(PRETOKEN_PATTERN)
    assert pat.findall("Hello, world!") == ["Hello", ",", " world", "!"]
    assert pat.findall("it's 12345") == ["it", "'s", " ", "123", "45"]


# ---- round trip --------------------------------------------------------------------------


def test_roundtrip_random_unicode(tok):
    rng = random.Random(1)
    for _ in range(300):
        s = random_text(rng, rng.randint(0, 120))
        assert tok.decode(tok.encode(s, allow_special=False)) == s


def test_roundtrip_every_byte_value_is_representable(tok):
    # Byte-level means no <unk>: even text never seen in training must round-trip exactly.
    s = "".join(chr(i) for i in range(0x20, 0x250)) + "\x00\x01\x7f"
    assert tok.decode(tok.encode(s, allow_special=False)) == s


def test_empty_string(tok):
    assert tok.encode("") == []
    assert tok.decode([]) == ""


# ---- special tokens ------------------------------------------------------------------------


def test_special_tokens_are_single_atomic_ids(tok):
    ids = tok.encode("<|user|>hi<|end|>")
    assert ids[0] == tok.token_id("<|user|>")
    assert ids[-1] == tok.token_id("<|end|>")
    assert tok.decode(ids) == "<|user|>hi<|end|>"
    assert all(i < tok.vocab_size for i in ids)


def test_special_text_is_plain_text_when_disallowed(tok):
    ids = tok.encode("<|user|>", allow_special=False)
    assert tok.token_id("<|user|>") not in ids
    assert tok.decode(ids) == "<|user|>"


def test_special_ids_come_after_all_merges(tok):
    assert tok.token_id(SPECIAL_TOKENS[0]) == 256 + len(tok.merges)
    assert tok.vocab_size == VOCAB


def test_special_text_in_training_data_is_not_merged():
    t = BPETokenizer.train(["<|user|> hello <|end|> " * 50], vocab_size=VOCAB)
    # no learned token may contain pieces of the special strings spanning punctuation
    assert not any(b"<|" in v for v in t.vocab)


def test_decode_rejects_out_of_range(tok):
    with pytest.raises(ValueError):
        tok.decode([tok.vocab_size])


# ---- training: determinism + equivalence with a naive reference ----------------------------


def naive_train(word_counts: dict[bytes, int], num_merges: int):
    """Slow textbook BPE: recount every pair from scratch each step. Same tie-break rule."""
    words = {tuple(w): c for w, c in word_counts.items()}
    merges = []
    for k in range(num_merges):
        pairs: Counter = Counter()
        for w, c in words.items():
            for p in itertools.pairwise(w):
                pairs[p] += c
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], tuple(-x for x in kv[0])))[0]
        merges.append(best)
        words = {
            tuple(_merge_pair(w, best, 256 + k)): c for w, c in _accumulate(words, best, 256 + k)
        }
    return merges


def _accumulate(words, best, new_id):
    merged: Counter = Counter()
    for w, c in words.items():
        merged[tuple(_merge_pair(w, best, new_id))] += c
    return merged.items()


def test_fast_training_matches_naive_reference():
    pat = re.compile(PRETOKEN_PATTERN)
    counts: Counter = Counter()
    for t in CORPUS:
        counts.update(pat.findall(t))
    word_counts = {c.encode(): n for c, n in counts.items()}
    assert train_bpe(word_counts, 60) == naive_train(word_counts, 60)


def test_training_is_deterministic():
    a = BPETokenizer.train(CORPUS, vocab_size=VOCAB)
    b = BPETokenizer.train(CORPUS, vocab_size=VOCAB)
    assert a.merges == b.merges


def test_training_stops_when_nothing_left_to_merge():
    # Corpus of single characters has no pairs: merges list may be shorter than requested.
    assert train_bpe({b"a": 5, b"b": 3}, 10) == []


def test_vocab_size_too_small_raises():
    with pytest.raises(ValueError):
        BPETokenizer.train(CORPUS, vocab_size=100)


# ---- encoding ------------------------------------------------------------------------------


def test_rank_based_encoding_equals_sequential_merge_order(tok):
    # Reference encoder: apply merges strictly in the order they were learned.
    pat = re.compile(PRETOKEN_PATTERN)
    rng = random.Random(2)
    for _ in range(100):
        s = random_text(rng, rng.randint(1, 60)) + " the dog. Lily played!"
        expected = []
        for chunk in pat.findall(s):
            ids = list(chunk.encode())
            for k, pair in enumerate(tok.merges):
                ids = _merge_pair(ids, pair, 256 + k)
            expected.extend(ids)
        assert tok.encode(s, allow_special=False) == expected


def test_training_text_compresses(tok):
    text = CORPUS[1]
    assert len(tok.encode(text)) < len(text.encode()) / 2


def test_cache_does_not_change_results(tok):
    s = "the lazy dog jumps. " * 5
    first = tok.encode(s)
    assert tok.encode(s) == first  # second call served from the cache


# ---- persistence + batching ----------------------------------------------------------------


def test_save_load_roundtrip(tok, tmp_path):
    tok.save(tmp_path / "t" / "tok.json")
    again = BPETokenizer.load(tmp_path / "t" / "tok.json")
    assert again.merges == tok.merges
    s = "Lily's café <|assistant|> 123456 🙂"
    assert again.encode(s) == tok.encode(s)


@pytest.mark.slow
def test_parallel_batch_equals_serial(tok):
    texts = [CORPUS[i % len(CORPUS)][: 50 + i] for i in range(12)]
    assert tok.encode_batch(texts, num_workers=2) == tok.encode_batch(texts, num_workers=1)
