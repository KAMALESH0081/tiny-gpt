"""Supervised fine-tuning through the trainer (Phase 9): it learns, resumes exactly, starts from a
checkpoint, weighs micro-batches by their trained targets, and behaves the same on 1 or 2 ranks."""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from test_training import tiny_config  # noqa: E402
from tinygpt.config import save_config  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.model.loss import IGNORE_INDEX  # noqa: E402
from tinygpt.posttrain.chat import ChatFormat, Message  # noqa: E402
from tinygpt.posttrain.packing import pack  # noqa: E402
from tinygpt.posttrain.sft_data import SFTData, write_split  # noqa: E402
from tinygpt.tokenizer import BPETokenizer  # noqa: E402
from tinygpt.training import train  # noqa: E402
from tinygpt.training.checkpoint import load_checkpoint  # noqa: E402
from tinygpt.utils.repro import seed_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# a key word -> the answer the model must learn (different lengths, so batches differ in targets)
ANSWERS = {
    "cat": "the cat sat on a warm mat",
    "red": "red balls",
    "lily": "Lily played with old toys and red balls while the cat sat",
    "toys": "old toys",
    "warm": "a warm mat while the little cat played",
    "mat": "the mat",
    "balls": "red balls and old toys on a warm mat",
    "little": "little Lily",
}


def make_chats(n: int, seed: int) -> list[list[Message]]:
    rng = random.Random(seed)
    keys = list(ANSWERS)
    return [
        [Message.user(f"{k} please"), Message.assistant(ANSWERS[k])]
        for k in (rng.choice(keys) for _ in range(n))
    ]


@pytest.fixture(scope="module")
def sft_dir(tmp_path_factory):
    texts = [f"{k} please" for k in ANSWERS] + list(ANSWERS.values())
    tok = BPETokenizer.train(texts * 20, vocab_size=320)
    fmt = ChatFormat(tok)
    d = tmp_path_factory.mktemp("sft_data")
    meta: dict = {"vocab_size": tok.vocab_size, "seq_len": 32, "val_sets": ["chat"]}
    for split, n, seed in (("train", 200, 0), ("val_chat", 40, 1)):
        packed = pack([fmt.render(c) for c in make_chats(n, seed)], 33, tok.pad_id)
        stats = write_split(d, split, packed, tok)
        meta["bytes_per_token" if split == "train" else split] = (
            stats["bytes_per_token"] if split == "train" else stats
        )
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def sft_config(tmp_path, **train_kw):
    cfg = tiny_config(tmp_path, **train_kw)
    return replace(cfg, data=replace(cfg.data, kind="sft"))


# ------------------------------------------------------------------ learning
def test_sft_training_learns_the_answers_and_logs_each_source(tmp_path, sft_dir):
    cfg = sft_config(tmp_path, max_steps=60)
    out = train(cfg, sft_dir, log=True)
    first, last = out["losses"][0][1], out["losses"][-1][1]
    assert first > 4.0 and last < first - 2.0  # ln(320) = 5.8; the answers are learnable by heart
    assert out["finished"] and out["step"] == 60
    with open(tmp_path / cfg.train.run_name / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert any(r["val_bpb_chat"] for r in rows)  # the per-source column of this dataset
    final_val = out["val"][-1][1]
    assert 0 < final_val < first


def test_sft_resume_is_bit_exact(tmp_path, sft_dir):
    straight = sft_config(tmp_path / "a", run_name="straight")
    train(straight, sft_dir, log=False)
    split = sft_config(tmp_path / "b", run_name="split")
    train(replace(split, train=replace(split.train, max_steps=10)), sft_dir, log=False)
    train(split, sft_dir, log=False)  # resumes from step 10
    a = load_checkpoint(tmp_path / "a" / "straight" / "last.pt")
    b = load_checkpoint(tmp_path / "b" / "split" / "last.pt")
    assert a["step"] == b["step"] == 20
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k


# ------------------------------------------------------------------ the loss weighting
def test_micro_batches_are_weighted_by_their_trained_targets(tmp_path, sft_dir):
    """Two micro-batches with different numbers of targets must combine as a mean over TARGETS,
    which is what one big batch of the same rows gives (the naive mean of means does not)."""
    seed = 1337
    data = SFTData(sft_dir, "train")
    n0, n1 = (int((data.get_batch(2, 32, seed, s)[1] != IGNORE_INDEX).sum()) for s in (0, 1))
    assert n0 != n1  # otherwise the test could not tell the two ways of averaging apart

    def first_loss(name, micro, accum):
        cfg = sft_config(tmp_path / name, micro_batch_size=micro, grad_accum_steps=accum,
                         max_steps=1, log_interval=1)  # fmt: skip
        return train(cfg, sft_dir, log=False)["losses"][0][1]

    two_halves = first_loss("halves", micro=2, accum=2)  # rows 0-1 then rows 2-3
    one_batch = first_loss("whole", micro=4, accum=1)  # rows 0-3 at once: the same four rows
    assert two_halves == pytest.approx(one_batch, abs=1e-5)

    # ... and the same number computed by hand, next to the naive average that would be wrong
    seed_everything(seed)
    model = GPT(sft_config(tmp_path / "ref").model).train()
    losses = []
    for s in (0, 1):
        x, y, seg = data.get_batch(2, 32, seed, s)
        losses.append(model(x, y, segment_ids=seg)[1].item())
    weighted = (n0 * losses[0] + n1 * losses[1]) / (n0 + n1)
    assert two_halves == pytest.approx(weighted, abs=1e-5)
    assert abs(weighted - sum(losses) / 2) > 1e-4  # the naive mean really is different here


# ------------------------------------------------------------------ init_from
def test_init_from_starts_from_a_checkpoints_weights_with_a_fresh_optimizer(tmp_path, sft_dir):
    base = sft_config(tmp_path / "base", run_name="base", max_steps=8)
    train(base, sft_dir, log=False)
    base_ck = tmp_path / "base" / "base" / "last.pt"

    tune = sft_config(tmp_path / "tune", run_name="tune", max_steps=1, init_from=str(base_ck))
    tune = replace(tune, optim=replace(tune.optim, lr=1e-9))  # one step that barely moves anything
    train(tune, sft_dir, log=False)
    ck = load_checkpoint(tmp_path / "tune" / "tune" / "last.pt")
    ref = load_checkpoint(base_ck)
    assert ck["step"] == 1  # a new run, not a continuation of step 8
    assert all(torch.allclose(ck["model"][k], ref["model"][k], atol=1e-6) for k in ref["model"])

    fresh = sft_config(tmp_path / "fresh", run_name="fresh", max_steps=1)
    train(replace(fresh, optim=replace(fresh.optim, lr=1e-9)), sft_dir, log=False)
    scratch = load_checkpoint(tmp_path / "fresh" / "fresh" / "last.pt")["model"]
    assert not torch.allclose(scratch["tok_emb.weight"], ref["model"]["tok_emb.weight"], atol=1e-3)


def test_init_from_a_missing_file_is_a_clear_error(tmp_path, sft_dir):
    cfg = sft_config(tmp_path, init_from=str(tmp_path / "nope.pt"))
    with pytest.raises(FileNotFoundError, match="init_from"):
        train(cfg, sft_dir, log=False)


# ------------------------------------------------------------------ 1 rank vs 2 ranks
def _run(tmp_path, sft_dir, run_name, nproc, max_steps):
    cfg = sft_config(tmp_path, run_name=run_name, micro_batch_size=2, grad_accum_steps=4)
    cfg_path = tmp_path / f"{run_name}.yaml"
    save_config(cfg, cfg_path)
    overrides = [
        f"train.out_dir={(tmp_path / 'runs').as_posix()}",
        f"train.max_steps={max_steps}",
        f"data.data_dir={sft_dir.parent.as_posix()}",
        f"data.dataset={sft_dir.name}",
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


@pytest.mark.slow
def test_two_ranks_follow_the_single_rank_trajectory_with_token_weighting(tmp_path, sft_dir):
    one = _run(tmp_path, sft_dir, "one", nproc=1, max_steps=10)
    two = _run(tmp_path, sft_dir, "two", nproc=2, max_steps=10)
    a, b = load_checkpoint(one)["model"], load_checkpoint(two)["model"]
    # the 2 ranks split the 4 micro-batches; the shares use the targets of BOTH ranks (all-reduced)
    assert max((a[k] - b[k]).abs().max().item() for k in a) < 1e-4
