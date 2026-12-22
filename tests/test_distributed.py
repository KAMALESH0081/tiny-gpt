"""Data-parallel training (Phase 5): same trajectory on 1 or N processes, resumable across sizes.

The end-to-end tests launch the real ``scripts/train.py`` under ``torch.distributed.run`` with the
CPU "gloo" backend, so they exercise exactly the code path used on Kaggle's 2 x T4 (with NCCL).
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from test_training import WORDS, tiny_config  # noqa: E402
from tinygpt.config import save_config  # noqa: E402
from tinygpt.data.loader import PrefetchLoader, TokenShards  # noqa: E402
from tinygpt.data.shards import build_shards  # noqa: E402
from tinygpt.tokenizer import BPETokenizer  # noqa: E402
from tinygpt.training.checkpoint import load_checkpoint  # noqa: E402
from tinygpt.training.trainer import _train  # noqa: E402
from tinygpt.utils.dist import DistContext, local_device  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def shards_dir(tmp_path_factory):
    rng = random.Random(1)
    docs = [
        " ".join(rng.choice(WORDS) for _ in range(rng.randint(20, 60))) + "." for _ in range(300)
    ]
    tok = BPETokenizer.train(docs, vocab_size=320)
    d = tmp_path_factory.mktemp("dp_data")
    build_shards(docs, tok, d, shard_tokens=2000, val_permille=100)
    return d


# ---- fast unit tests -----------------------------------------------------------------------


def test_strided_loaders_partition_the_single_process_stream(shards_dir):
    ts = TokenShards(shards_dir, "train")
    kw = dict(batch_size=3, seq_len=16, seed=5)
    single = PrefetchLoader(ts, **kw)
    ranks = [PrefetchLoader(ts, start_step=r, stride=2, **kw) for r in range(2)]
    try:
        for _ in range(3):  # one optimizer step of 4 micro-batches = 2 per rank
            want = [next(single) for _ in range(4)]
            got = [next(ranks[0]), next(ranks[1]), next(ranks[0]), next(ranks[1])]
            for (wx, wy), (gx, gy) in zip(want, got, strict=True):
                assert torch.equal(wx, gx) and torch.equal(wy, gy)
    finally:
        for ld in (single, *ranks):
            ld.close()


def test_accumulation_must_divide_across_ranks(tmp_path, shards_dir):
    cfg = tiny_config(tmp_path, grad_accum_steps=3)
    with pytest.raises(ValueError, match="divisible"):
        _train(cfg, shards_dir, False, DistContext(rank=0, world_size=2))


def test_local_device_maps_rank_to_its_own_gpu():
    assert local_device(DistContext(), "auto") == "auto"  # single process: unchanged
    assert local_device(DistContext(1, 2, 1), "cpu") == "cpu"
    assert local_device(DistContext(1, 2, 1), "cuda") == "cuda:1"


# ---- end to end (spawns processes) ---------------------------------------------------------


def _run_train(tmp_path, shards_dir, run_name, nproc, max_steps, accum=4):
    cfg = tiny_config(tmp_path, run_name=run_name, micro_batch_size=2, grad_accum_steps=accum)
    cfg_path = tmp_path / f"{run_name}.yaml"
    save_config(cfg, cfg_path)
    overrides = [
        f"train.out_dir={(tmp_path / 'runs').as_posix()}",
        f"train.max_steps={max_steps}",
        f"data.data_dir={shards_dir.parent.as_posix()}",
        f"data.dataset={shards_dir.name}",
    ]
    script = str(ROOT / "scripts" / "train.py")
    if nproc == 1:
        cmd = [sys.executable, script, str(cfg_path), *overrides]
    else:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
               f"--nproc_per_node={nproc}", script, str(cfg_path), *overrides]  # fmt: skip
    env = {**os.environ, "USE_LIBUV": "0", "OMP_NUM_THREADS": "1"}
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=ROOT, timeout=300)
    assert res.returncode == 0, res.stdout[-2000:] + res.stderr[-3000:]
    return tmp_path / "runs" / run_name / "last.pt"


def _max_weight_diff(path_a, path_b) -> float:
    a, b = load_checkpoint(path_a)["model"], load_checkpoint(path_b)["model"]
    return max((a[k] - b[k]).abs().max().item() for k in a)


@pytest.mark.slow
def test_two_processes_follow_the_single_process_trajectory(tmp_path, shards_dir):
    one = _run_train(tmp_path, shards_dir, "one", nproc=1, max_steps=12)
    two = _run_train(tmp_path, shards_dir, "two", nproc=2, max_steps=12)
    assert load_checkpoint(two)["step"] == 12
    # Same global batch and same math; only the float summation order of 4 micro-batch gradients
    # differs. Training on the wrong data would differ by ~1e-2 or more after 12 steps.
    assert _max_weight_diff(one, two) < 1e-4


@pytest.mark.slow
def test_resume_on_a_different_number_of_processes(tmp_path, shards_dir):
    straight = _run_train(tmp_path, shards_dir, "straight", nproc=1, max_steps=12)
    # Same run directory: 2 processes for 6 steps, then 1 process continues to 12.
    cfg_name = "mixed"
    _run_train(tmp_path, shards_dir, cfg_name, nproc=2, max_steps=6)
    mixed = _run_train(tmp_path, shards_dir, cfg_name, nproc=1, max_steps=12)
    assert load_checkpoint(mixed)["step"] == 12
    assert _max_weight_diff(straight, mixed) < 1e-4
