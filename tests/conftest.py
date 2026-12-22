"""Skip tests marked ``gpu`` on machines without CUDA (laptop, CI); they run on Kaggle."""

import pytest
import torch


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def tiny_shards(tmp_path_factory):
    """A few hundred tiny synthetic documents tokenized with a 320-token BPE (seconds to build)."""
    import random

    from test_training import WORDS
    from tinygpt.data.shards import build_shards
    from tinygpt.tokenizer import BPETokenizer

    rng = random.Random(2)
    docs = [
        " ".join(rng.choice(WORDS) for _ in range(rng.randint(20, 60))) + "." for _ in range(300)
    ]
    tok = BPETokenizer.train(docs, vocab_size=320)
    d = tmp_path_factory.mktemp("tiny_shards")
    build_shards(docs, tok, d, shard_tokens=2000, val_permille=100)
    return d
