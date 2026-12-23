"""Mixed datasets (Phase 8): merging sources, a validation set per source, training on a mix."""

from __future__ import annotations

import csv
import json
import math
import random

import pytest

torch = pytest.importorskip("torch")

from tinygpt.data.loader import TokenShards  # noqa: E402
from tinygpt.data.mix import mix_datasets  # noqa: E402
from tinygpt.data.shards import build_shards  # noqa: E402
from tinygpt.tokenizer import BPETokenizer  # noqa: E402
from tinygpt.training import train  # noqa: E402

STORY = ["the", "red", "ball", "and", "a", "little", "dog", "ran", "to", "play", "with", "her"]
SCIENCE = ["cells", "divide", "energy", "from", "the", "sun", "drives", "plants", "to", "grow"]


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    """Two tiny sources with different words, tokenized by one shared tokenizer."""
    rng = random.Random(5)

    def docs(words, n):
        return [
            " ".join(rng.choice(words) for _ in range(rng.randint(20, 60))) + "." for _ in range(n)
        ]

    a, b = docs(STORY, 300), docs(SCIENCE, 200)
    tok = BPETokenizer.train(a + b, vocab_size=320)
    root = tmp_path_factory.mktemp("mix_sources")
    for name, d in (("a", a), ("b", b)):
        build_shards(d, tok, root / name, shard_tokens=2000, val_permille=100)
    return {"a": root / "a", "b": root / "b"}


def meta_of(path):
    return json.loads((path / "meta.json").read_text())


def test_mix_is_the_union_with_one_validation_set_per_source(sources, tmp_path):
    ma, mb = meta_of(sources["a"]), meta_of(sources["b"])
    meta = mix_datasets(sources, tmp_path / "mix")
    assert meta["train"]["tokens"] == ma["train"]["tokens"] + mb["train"]["tokens"]
    assert meta["val"]["tokens"] == ma["val"]["tokens"] + mb["val"]["tokens"]
    assert meta["val_sets"] == ["a", "b"] and meta["sources"]["b"]["num_docs"] == mb["num_docs"]
    # the loader sees the union (the sampling share of a source is its token share) ...
    out = tmp_path / "mix"
    assert TokenShards(out, "train").total_tokens == meta["train"]["tokens"]
    assert TokenShards(out, "val").total_tokens == meta["val"]["tokens"]
    # ... and each source's own validation set, with that source's own bytes per token
    for name, m in (("a", ma), ("b", mb)):
        assert TokenShards(out, f"val_{name}").total_tokens == m["val"]["tokens"]
        assert meta[f"val_{name}"]["bytes_per_token"] == m["bytes_per_token"]
    total_tokens = (
        ma["train"]["tokens"] + ma["val"]["tokens"] + mb["train"]["tokens"] + mb["val"]["tokens"]
    )
    assert meta["bytes_per_token"] == pytest.approx(
        (ma["num_bytes"] + mb["num_bytes"]) / total_tokens
    )


def test_cap_keeps_whole_shards_and_bad_input_is_refused(sources, tmp_path):
    first = meta_of(sources["a"])["train"]["shards"][0]["tokens"]  # shards are 2,000 tokens
    capped = mix_datasets(sources, tmp_path / "capped", {"a": first}, link=False)
    assert capped["sources"]["a"]["train_tokens"] == first
    assert capped["sources"]["a"]["train_tokens_available"] > first
    with pytest.raises(ValueError, match="keeps no shard"):
        mix_datasets(sources, tmp_path / "none", {"a": 1})
    with pytest.raises(ValueError, match="letters, digits"):
        mix_datasets({"a-b": sources["a"]}, tmp_path / "badname")
    other = tmp_path / "other_tokenizer"
    other.mkdir()
    bad = meta_of(sources["b"]) | {"tokenizer_fingerprint": "0123456789abcdef"}
    (other / "meta.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="same tokenizer"):
        mix_datasets({"a": sources["a"], "b": other}, tmp_path / "mismatch")


def test_training_on_a_mix_logs_each_source_separately(sources, tmp_path):
    from test_training import tiny_config

    mix = tmp_path / "mix"
    mix_datasets(sources, mix)
    cfg = tiny_config(tmp_path / "run", max_steps=10, eval_interval=5)
    train(cfg, mix, log=True)
    run = tmp_path / "run" / cfg.train.run_name
    rows = list(csv.DictReader(open(run / "metrics.csv", newline="")))  # noqa: SIM115
    evals = [r for r in rows if r["val_bpb"]]
    assert len(evals) == 2 and all(r["val_bpb_a"] and r["val_bpb_b"] for r in evals)
    assert all(not r["val_bpb_a"] for r in rows if not r["val_bpb"])  # only at evaluations
    result = json.loads((run / "result.json").read_text())
    assert set(result["val_bpb_sources"]) == {"a", "b"}
    assert [s for s, _ in result["val_bpb_sources"]["a"]] == [5, 10]
    # The headline is the sources' bits per byte weighted by the bytes of their full validation
    # sets. (It once came from one pass over the union set, which is read front to back: with
    # eval_steps batches all inside source "a", source "b" was never measured at all.)
    meta = json.loads((mix / "meta.json").read_text())
    tokens = {n: meta[f"val_{n}"]["tokens"] for n in "ab"}
    weight = {n: tokens[n] * meta[f"val_{n}"]["bytes_per_token"] for n in "ab"}
    for r in evals:
        expected = sum(weight[n] * float(r[f"val_bpb_{n}"]) for n in "ab") / sum(weight.values())
        assert float(r["val_bpb"]) == pytest.approx(expected, rel=1e-9)
        nats_per_token = expected * math.log(2) * sum(weight.values()) / sum(tokens.values())
        assert float(r["val_loss"]) == pytest.approx(nats_per_token, rel=1e-9)
    assert result["final_val_bpb"] == pytest.approx(float(evals[-1]["val_bpb"]))
