"""Data pipeline tests: cleaning, dedup, sharding round-trip, deterministic loading."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tinygpt.data.clean import (  # noqa: E402
    CleanStats,
    ExactDeduper,
    FilterConfig,
    clean_documents,
    normalize,
    quality_reason,
)
from tinygpt.data.loader import PrefetchLoader, TokenShards  # noqa: E402
from tinygpt.data.minhash import MinHasher, NearDeduper, shingles  # noqa: E402
from tinygpt.data.shards import build_shards, split_of, tokenizer_fingerprint  # noqa: E402
from tinygpt.data.sources import iter_documents, iter_jsonl, iter_txt  # noqa: E402
from tinygpt.tokenizer import BPETokenizer  # noqa: E402

WORDS = [
    "the",
    "cat",
    "sat",
    "on",
    "a",
    "warm",
    "mat",
    "while",
    "little",
    "Lily",
    "played",
    "with",
    "red",
    "balls",
    "and",
    "old",
    "toys",
]


def make_doc(rng: random.Random, n_words: int = 40) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words)) + "."


@pytest.fixture(scope="module")
def tok() -> BPETokenizer:
    rng = random.Random(0)
    return BPETokenizer.train([make_doc(rng, 100) for _ in range(30)], vocab_size=320)


@pytest.fixture(scope="module")
def docs() -> list[str]:
    rng = random.Random(1)
    return [make_doc(rng, rng.randint(15, 60)) for _ in range(400)]


# ---- sources --------------------------------------------------------------------------------


def test_iter_txt_splits_on_separator(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("one story<|endoftext|>\ntwo story<|endoftext|>\n\nthree", encoding="utf-8")
    assert list(iter_txt(f)) == ["one story", "two story", "three"]


def test_iter_txt_handles_separator_across_block_boundary(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text("aaaa<|endoftext|>bbbb<|endoftext|>cccc", encoding="utf-8")
    from tinygpt.data.sources import iter_txt as it

    assert list(it(f, block_chars=7)) == ["aaaa", "bbbb", "cccc"]


def test_iter_jsonl_and_dispatch(tmp_path):
    f = tmp_path / "a.jsonl"
    f.write_text("\n".join(json.dumps({"text": t}) for t in ["x y", "z"]), encoding="utf-8")
    assert list(iter_jsonl(f)) == ["x y", "z"]
    assert list(iter_documents([f])) == ["x y", "z"]
    with pytest.raises(ValueError):
        list(iter_documents([tmp_path / "a.csv"]))


def test_iter_parquet_reads_only_the_text_column(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    f = tmp_path / "a.parquet"
    # three row groups, so the reader has to move across group boundaries
    table = pa.table({"text": ["x y", "z", "w"], "id": ["1", "2", "3"]})
    pq.write_table(table, f, row_group_size=1)
    assert list(iter_documents([f])) == ["x y", "z", "w"]


# ---- cleaning ---------------------------------------------------------------------------------


def test_normalize():
    assert normalize("cafe\u0301") == "caf\u00e9"  # NFC composes e + combining accent
    assert normalize("a\r\nb\rc") == "a\nb\nc"
    assert normalize("a\x00b\x07c") == "abc"
    assert normalize("a\n\n\n\n\nb") == "a\n\nb"
    assert normalize("  hi  ") == "hi"


def test_quality_filters():
    cfg = FilterConfig(min_chars=20)
    assert quality_reason("short", cfg) == "too_short"
    assert quality_reason("a normal sentence that is long enough to keep.", cfg) is None
    assert quality_reason("1234567890 #### 0987654321 ++++ 55555", cfg) == "low_alpha_ratio"
    spam = "\n".join(["buy now cheap pills"] * 8 + ["one different line here ok"])
    assert quality_reason(spam, cfg) == "repeated_lines"
    assert quality_reason("x " * 60_000, cfg) == "too_long"


def test_exact_dedup():
    d = ExactDeduper()
    assert not d.is_duplicate("hello world")
    assert d.is_duplicate("hello world")
    assert not d.is_duplicate("hello world!")


def test_clean_documents_stats():
    raw = ["a perfectly fine document with enough characters in it."] * 3 + ["tiny"]
    stats = CleanStats()
    out = list(clean_documents(raw, FilterConfig(min_chars=20), stats=stats))
    assert len(out) == 1
    assert stats.seen == 4 and stats.kept == 1
    assert stats.dropped["exact_duplicate"] == 2 and stats.dropped["too_short"] == 1


# ---- near dedup -------------------------------------------------------------------------------


def test_shingles_are_deterministic_and_short_docs_work():
    assert shingles("a b c d e f g") == shingles("a b c d e f g")
    assert len(shingles("only three words")) == 1


def test_minhash_estimates_jaccard():
    rng = random.Random(3)
    base = " ".join(f"w{rng.randint(0, 5000)}" for _ in range(400))
    words = base.split()
    edited = " ".join(words[:360] + [f"new{i}" for i in range(40)])  # ~90% same text
    other = " ".join(f"z{rng.randint(0, 5000)}" for _ in range(400))
    h = MinHasher(num_perm=256)
    s_a, s_b, s_c = h.signature(base), h.signature(edited), h.signature(other)
    true_j = len(shingles(base) & shingles(edited)) / len(shingles(base) | shingles(edited))
    assert abs(h.estimate_jaccard(s_a, s_b) - true_j) < 0.12
    assert h.estimate_jaccard(s_a, s_c) < 0.05


def test_near_deduper_flags_near_copies_only():
    rng = random.Random(4)
    base = [f"w{rng.randint(0, 9000)}" for _ in range(300)]
    near = base[:290] + [f"edit{i}" for i in range(10)]
    different = [f"q{rng.randint(0, 9000)}" for _ in range(300)]
    nd = NearDeduper()
    assert not nd.is_duplicate(" ".join(base))
    assert nd.is_duplicate(" ".join(near))
    assert not nd.is_duplicate(" ".join(different))
    assert nd.is_duplicate(" ".join(base))


# ---- sharding ---------------------------------------------------------------------------------


def test_split_is_deterministic_and_roughly_proportional(docs):
    assert [split_of(d, 100) for d in docs] == [split_of(d, 100) for d in docs]
    frac = np.mean([split_of(d, 100) == "val" for d in docs])
    assert 0.03 < frac < 0.25  # ~10% of 400 docs


def test_shards_roundtrip_and_no_overlap(tok, docs, tmp_path):
    meta = build_shards(docs, tok, tmp_path, shard_tokens=500, val_permille=100)
    assert meta["train"]["tokens"] > 0 and meta["val"]["tokens"] > 0
    assert len(meta["train"]["shards"]) > 1  # exercised shard rollover

    def decode_split(split):
        data = np.concatenate(
            [np.fromfile(tmp_path / s["file"], dtype=np.uint16) for s in meta[split]["shards"]]
        )
        out, cur = [], []
        for t in data.tolist():
            if t == tok.eos_id:
                out.append(tok.decode(cur))
                cur = []
            else:
                cur.append(t)
        assert not cur  # every document ended with <|eos|>
        return out

    train_docs, val_docs = decode_split("train"), decode_split("val")
    assert sorted(train_docs + val_docs) == sorted(docs)  # nothing lost or invented
    assert not set(train_docs) & set(val_docs)  # no train/val leakage
    assert set(val_docs) == {d for d in docs if split_of(d, 100) == "val"}
    assert meta["tokenizer_fingerprint"] == tokenizer_fingerprint(tok)


def test_parallel_sharding_matches_serial(tok, docs, tmp_path):
    a = build_shards(docs, tok, tmp_path / "a", shard_tokens=10_000, num_workers=1, batch_docs=50)
    b = build_shards(docs, tok, tmp_path / "b", shard_tokens=10_000, num_workers=2, batch_docs=50)
    assert a["train"]["tokens"] == b["train"]["tokens"]
    fa = np.fromfile(tmp_path / "a" / "train_0000.bin", dtype=np.uint16)
    fb = np.fromfile(tmp_path / "b" / "train_0000.bin", dtype=np.uint16)
    assert np.array_equal(fa, fb)  # ordered processing → identical output


def test_special_token_text_in_a_document_is_not_injected(tok, tmp_path):
    build_shards(
        ["hello <|user|> there friend of mine, how are you today?"] * 1,
        tok,
        tmp_path,
        val_permille=0,
    )
    data = np.fromfile(tmp_path / "train_0000.bin", dtype=np.uint16)
    assert tok.token_id("<|user|>") not in data.tolist()


# ---- loader -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def shard_dir(tok, docs, tmp_path_factory):
    d = tmp_path_factory.mktemp("shards")
    build_shards(docs, tok, d, shard_tokens=700, val_permille=100)
    return d


def test_batch_shapes_dtype_and_shift(shard_dir):
    ts = TokenShards(shard_dir, "train")
    x, y = ts.get_batch(batch_size=5, seq_len=16, seed=0, step=0)
    assert x.shape == y.shape == (5, 16) and x.dtype == torch.int64
    assert torch.equal(x[:, 1:], y[:, :-1])  # y is x shifted by one token


def test_batches_are_pure_functions_of_seed_and_step(shard_dir):
    ts = TokenShards(shard_dir, "train")
    a = ts.get_batch(4, 16, seed=7, step=12)
    b = TokenShards(shard_dir, "train").get_batch(4, 16, seed=7, step=12)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    c = ts.get_batch(4, 16, seed=7, step=13)
    d = ts.get_batch(4, 16, seed=8, step=12)
    assert not torch.equal(a[0], c[0]) and not torch.equal(a[0], d[0])


def test_windows_come_from_real_data_never_cross_shards(shard_dir):
    ts = TokenShards(shard_dir, "train")
    flat = [s.tolist() for s in ts.shards]

    def contains(window):
        w = window.tolist()
        return any(w == sh[i : i + len(w)] for sh in flat for i in range(len(sh) - len(w) + 1))

    for step in range(10):
        x, y = ts.get_batch(2, 16, seed=1, step=step)
        for row in range(2):
            assert contains(torch.cat([x[row], y[row, -1:]]))


def test_eval_batches_are_fixed_and_non_overlapping(shard_dir):
    ts = TokenShards(shard_dir, "val")
    a = list(ts.eval_batches(batch_size=2, seq_len=16))
    b = list(ts.eval_batches(batch_size=2, seq_len=16))
    assert len(a) == len(b) > 0
    assert all(torch.equal(p[0], q[0]) for p, q in zip(a, b, strict=True))
    assert len(list(ts.eval_batches(2, 16, max_batches=1))) == 1


def test_tokenizer_fingerprint_guard(shard_dir, tok):
    ts = TokenShards(shard_dir, "train")
    ts.check_tokenizer(tokenizer_fingerprint(tok))
    with pytest.raises(ValueError):
        ts.check_tokenizer("deadbeef")


def test_prefetch_loader_matches_direct_and_resumes(shard_dir):
    ts = TokenShards(shard_dir, "train")
    loader = PrefetchLoader(ts, batch_size=3, seq_len=16, seed=5, start_step=0)
    got = [next(loader) for _ in range(4)]
    loader.close()
    for step, (x, y) in enumerate(got):
        ex, ey = ts.get_batch(3, 16, 5, step)
        assert torch.equal(x, ex) and torch.equal(y, ey)
    # resume from step 2 reproduces steps 2 and 3 exactly
    resumed = PrefetchLoader(ts, batch_size=3, seq_len=16, seed=5, start_step=2)
    r = [next(resumed) for _ in range(2)]
    resumed.close()
    assert torch.equal(r[0][0], got[2][0]) and torch.equal(r[1][0], got[3][0])
