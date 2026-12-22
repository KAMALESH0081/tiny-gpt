"""Optimizer, schedule, loss-scaler, checkpoint and trainer tests (CPU)."""

from __future__ import annotations

import csv
import itertools
import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tinygpt.config import Config, OptimConfig, load_config  # noqa: E402
from tinygpt.data.shards import build_shards  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.optim import AdamW, LossScaler, lr_at, split_decay_groups  # noqa: E402
from tinygpt.tokenizer import BPETokenizer  # noqa: E402
from tinygpt.training import train  # noqa: E402
from tinygpt.training.checkpoint import (  # noqa: E402
    find_resume_checkpoint,
    load_checkpoint,
    save_checkpoint,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


# ---- AdamW -----------------------------------------------------------------------------------


def test_adamw_matches_torch_reference_implementation():
    # torch.optim.AdamW is used ONLY here, as an independent oracle for our own implementation.
    torch.manual_seed(0)
    w1 = torch.nn.Parameter(torch.randn(6, 5))
    b1 = torch.nn.Parameter(torch.randn(5))
    w2, b2 = torch.nn.Parameter(w1.detach().clone()), torch.nn.Parameter(b1.detach().clone())
    ours = AdamW(
        [{"params": [w1], "weight_decay": 0.1}, {"params": [b1], "weight_decay": 0.0}],
        lr=1e-2, betas=(0.9, 0.95), eps=1e-8,
    )  # fmt: skip
    ref = torch.optim.AdamW(
        [{"params": [w2], "weight_decay": 0.1}, {"params": [b2], "weight_decay": 0.0}],
        lr=1e-2, betas=(0.9, 0.95), eps=1e-8,
    )  # fmt: skip
    for step in range(25):
        g = torch.Generator().manual_seed(step)
        for p, q in ((w1, w2), (b1, b2)):
            grad = torch.randn(p.shape, generator=g)
            p.grad, q.grad = grad.clone(), grad.clone()
        ours.step()
        ref.step()
    assert torch.allclose(w1, w2, atol=1e-6) and torch.allclose(b1, b2, atol=1e-6)


def test_adamw_minimizes_a_quadratic():
    p = torch.nn.Parameter(torch.tensor([3.0, -2.0]))
    opt = AdamW([p], lr=0.1, weight_decay=0.0)
    for _ in range(300):
        p.grad = 2 * p.detach()
        opt.step()
    assert p.abs().max() < 0.05


def test_weight_decay_is_decoupled_and_only_on_matrices():
    cfg = load_config(CONFIGS / "debug_cpu.yaml").model
    model = GPT(cfg)
    groups = split_decay_groups(model, 0.1, 1e-3)
    assert all(p.ndim >= 2 for p in groups[0]["params"])
    assert all(p.ndim == 1 for p in groups[1]["params"])  # RMSNorm gains: no decay
    assert groups[0]["weight_decay"] == 0.1 and groups[1]["weight_decay"] == 0.0
    # zero gradient + decay shrinks weights by exactly (1 - lr*wd)
    p = torch.nn.Parameter(torch.ones(3, 3))
    p.grad = torch.zeros_like(p)
    AdamW([p], lr=0.1, weight_decay=0.5).step()
    assert torch.allclose(p, torch.full((3, 3), 1 - 0.1 * 0.5))


def test_adamw_state_dict_roundtrip():
    def make():
        p = torch.nn.Parameter(torch.ones(4))
        return p, AdamW([p], lr=0.05)

    p1, o1 = make()
    for _ in range(5):
        p1.grad = torch.full((4,), 0.3)
        o1.step()
    p2, o2 = make()
    p2.data.copy_(p1.data)
    o2.load_state_dict(o1.state_dict())
    for o, p in ((o1, p1), (o2, p2)):
        p.grad = torch.full((4,), 0.3)
        o.step()
    assert torch.equal(p1, p2) and o2.step_count == 6


# ---- schedules -------------------------------------------------------------------------------


def test_cosine_schedule_shape():
    c = OptimConfig(lr=1.0, schedule="cosine", warmup_steps=10, min_lr_ratio=0.1)
    assert lr_at(0, c, 100) == pytest.approx(0.1)  # first warmup step is lr/warmup
    assert lr_at(9, c, 100) == pytest.approx(1.0)  # end of warmup
    assert lr_at(10, c, 100) == pytest.approx(1.0)  # start of cosine
    assert lr_at(55, c, 100) == pytest.approx(0.55, abs=0.01)  # midpoint = (1 + 0.1) / 2
    assert lr_at(100, c, 100) == pytest.approx(0.1)  # floor
    lrs = [lr_at(s, c, 100) for s in range(10, 101)]
    assert all(a >= b - 1e-9 for a, b in itertools.pairwise(lrs))  # monotone decay


def test_wsd_schedule_shape():
    c = OptimConfig(lr=1.0, schedule="wsd", warmup_steps=10, decay_frac=0.2, min_lr_ratio=0.0)
    assert lr_at(9, c, 100) == pytest.approx(1.0)
    assert all(lr_at(s, c, 100) == 1.0 for s in range(10, 80))  # stable plateau
    assert lr_at(80, c, 100) == pytest.approx(1.0)  # decay starts at step 80
    assert lr_at(90, c, 100) == pytest.approx(0.5)
    assert lr_at(100, c, 100) == pytest.approx(0.0)


def test_wsd_plateau_does_not_depend_on_total_steps():
    c = OptimConfig(lr=1.0, schedule="wsd", warmup_steps=10, decay_frac=0.1)
    assert lr_at(500, c, 1000) == lr_at(500, c, 5000) == 1.0  # can extend a run freely


# ---- loss scaler / clipping ------------------------------------------------------------------


def test_clipping_matches_torch_clip_grad_norm():
    ps = [torch.nn.Parameter(torch.randn(5, 4)), torch.nn.Parameter(torch.randn(7))]
    for p in ps:
        p.grad = torch.randn_like(p) * 3
    ref = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    for r, p in zip(ref, ps, strict=True):
        r.grad = p.grad.clone()
    expected_norm = torch.nn.utils.clip_grad_norm_(ref, 1.0)  # oracle (test only)
    norm, ok = LossScaler(enabled=False).unscale_and_clip(ps, 1.0)
    assert ok and norm == pytest.approx(float(expected_norm), rel=1e-5)
    for p, r in zip(ps, ref, strict=True):
        assert torch.allclose(p.grad, r.grad, atol=1e-5)
    assert math.sqrt(sum(p.grad.pow(2).sum().item() for p in ps)) == pytest.approx(1.0, abs=1e-3)


def test_no_clip_when_norm_is_below_threshold():
    p = torch.nn.Parameter(torch.zeros(3))
    p.grad = torch.tensor([0.1, 0.0, 0.0])
    LossScaler(enabled=False).unscale_and_clip([p], 1.0)
    assert p.grad[0].item() == pytest.approx(0.1)


def test_loss_scaler_unscales_gradients():
    s = LossScaler(enabled=True, init_scale=1024.0)
    p = torch.nn.Parameter(torch.ones(4))
    (s.scale_loss((p * 2).sum())).backward()  # grads are 2 * 1024 now
    norm, ok = s.unscale_and_clip([p], max_norm=0)
    assert ok and torch.allclose(p.grad, torch.full((4,), 2.0))
    assert norm == pytest.approx(4.0)  # sqrt(4 * 2²), the TRUE norm


def test_loss_scaler_backs_off_on_overflow_then_grows():
    s = LossScaler(enabled=True, init_scale=1024.0, growth_interval=3)
    p = torch.nn.Parameter(torch.ones(2))
    p.grad = torch.tensor([float("inf"), 1.0])
    _, ok = s.unscale_and_clip([p], 1.0)
    assert not ok and s.scale == 512.0 and s.skipped_steps == 1
    for _ in range(3):
        p.grad = torch.ones(2)
        assert s.unscale_and_clip([p], 1.0)[1]
    assert s.scale == 1024.0  # doubled after 3 good steps
    p.grad = torch.tensor([float("nan"), 0.0])
    assert not s.unscale_and_clip([p], 1.0)[1]


# ---- checkpoints -----------------------------------------------------------------------------


def test_checkpoint_roundtrip_and_corruption_fallback(tmp_path):
    save_checkpoint(tmp_path, {"step": 1, "w": torch.ones(2)})
    save_checkpoint(tmp_path, {"step": 2, "w": torch.zeros(2)})
    assert find_resume_checkpoint(tmp_path).name == "last.pt"
    assert load_checkpoint(tmp_path / "last.pt")["step"] == 2
    assert not list(tmp_path.glob("*.tmp"))  # atomic write leaves no temp file
    (tmp_path / "last.pt").write_bytes(b"corrupt")  # simulate a crash mid-write
    assert find_resume_checkpoint(tmp_path).name == "last_prev.pt"
    assert load_checkpoint(tmp_path / "last_prev.pt")["step"] == 1
    assert find_resume_checkpoint(tmp_path / "missing") is None


# ---- trainer end to end ----------------------------------------------------------------------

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


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    rng = random.Random(0)
    docs = [
        " ".join(rng.choice(WORDS) for _ in range(rng.randint(20, 60))) + "." for _ in range(300)
    ]
    tok = BPETokenizer.train(docs, vocab_size=320)
    d = tmp_path_factory.mktemp("tiny_data")
    build_shards(docs, tok, d, shard_tokens=2000, val_permille=100)
    return d


def tiny_config(tmp_path: Path, **train_kw) -> Config:
    cfg = load_config(CONFIGS / "debug_cpu.yaml")
    cfg = replace(
        cfg,
        model=replace(cfg.model, vocab_size=320, seq_len=32, d_model=48, n_head=4, n_kv_head=2),
        optim=replace(cfg.optim, lr=3e-3, warmup_steps=3, decay_frac=0.0),
        train=replace(
            cfg.train,
            **{
                **dict(out_dir=str(tmp_path), max_steps=20, micro_batch_size=4, grad_accum_steps=2,
                       log_interval=2, eval_interval=10, eval_steps=2, ckpt_interval=5),
                **train_kw,
            },
        ),
    )  # fmt: skip
    return cfg


def test_training_reduces_loss_and_writes_logs(tmp_path, data_dir):
    cfg = tiny_config(tmp_path, max_steps=60)
    out = train(cfg, data_dir, log=True)
    first, last = out["losses"][0][1], out["losses"][-1][1]
    assert first > 5.0 and last < first - 1.0  # ln(320) = 5.77 → clearly learning
    assert out["finished"] and out["step"] == 60
    with open(tmp_path / cfg.train.run_name / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert any(r["val_loss"] for r in rows) and all("tokens_per_sec" in r for r in rows)
    assert (tmp_path / cfg.train.run_name / "config.yaml").exists()


def test_resume_is_bit_exact(tmp_path, data_dir):
    straight = tiny_config(tmp_path / "a", run_name="straight")
    train(straight, data_dir, log=False)

    split = tiny_config(tmp_path / "b", run_name="split")
    train(replace(split, train=replace(split.train, max_steps=10)), data_dir, log=False)
    train(split, data_dir, log=False)  # resumes from step 10 and runs to 20

    a = load_checkpoint(tmp_path / "a" / "straight" / "last.pt")
    b = load_checkpoint(tmp_path / "b" / "split" / "last.pt")
    assert a["step"] == b["step"] == 20
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k  # identical weights, bit for bit


def test_time_budget_stops_gracefully_and_can_resume(tmp_path, data_dir):
    cfg = tiny_config(tmp_path, max_minutes=1e-9)  # budget already exceeded after one step
    out = train(cfg, data_dir, log=False)
    assert not out["finished"] and out["step"] == 1
    assert (tmp_path / cfg.train.run_name / "last.pt").exists()
    out2 = train(replace(cfg, train=replace(cfg.train, max_minutes=0.0)), data_dir, log=False)
    assert out2["finished"] and out2["step"] == 20


def test_vocab_mismatch_is_rejected(tmp_path, data_dir):
    cfg = tiny_config(tmp_path)
    cfg = replace(cfg, model=replace(cfg.model, vocab_size=512))
    with pytest.raises(ValueError, match="vocab_size"):
        train(cfg, data_dir, log=False)


def test_z_loss_only_applies_in_training_mode():
    cfg = replace(load_config(CONFIGS / "debug_cpu.yaml").model, z_loss=1e-2)
    torch.manual_seed(0)
    model = GPT(cfg)
    ids = torch.randint(0, cfg.vocab_size, (2, 16))
    model.train()
    with_z = model(ids, ids.roll(-1, 1))[1].item()
    model.eval()
    ce_only = model(ids, ids.roll(-1, 1))[1].item()
    assert with_z > ce_only  # the penalty is positive and absent at eval time
