"""Multi-tensor (foreach) AdamW and gradient clipping must match the readable loop versions."""

from __future__ import annotations

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from test_training import tiny_config  # noqa: E402
from tinygpt.optim import AdamW, LossScaler  # noqa: E402
from tinygpt.training import train  # noqa: E402
from tinygpt.training.checkpoint import load_checkpoint  # noqa: E402


def _params(seed: int):
    g = torch.Generator().manual_seed(seed)
    shapes = [(6, 5), (5,), (4, 4), (7,)]
    return [torch.nn.Parameter(torch.randn(*s, generator=g)) for s in shapes]


def test_foreach_adamw_matches_the_loop_version_over_many_steps():
    a, b = _params(0), _params(0)
    kw = dict(lr=1e-2, betas=(0.9, 0.95), eps=1e-8)

    def groups(ps):
        return [{"params": ps[:2], "weight_decay": 0.1}, {"params": ps[2:], "weight_decay": 0.0}]

    loop = AdamW(groups(a), **kw)
    fast = AdamW(groups(b), foreach=True, **kw)
    for step in range(20):
        g = torch.Generator().manual_seed(100 + step)
        for p, q in zip(a, b, strict=True):
            grad = torch.randn(p.shape, generator=g)
            p.grad, q.grad = grad.clone(), grad.clone()
        b[3].grad = None if step % 5 == 2 else b[3].grad  # a missing gradient is skipped
        if b[3].grad is None:
            a[3].grad = None
        loop.step()
        fast.step()
    for p, q in zip(a, b, strict=True):
        assert torch.allclose(p, q, atol=1e-6)
    for p, q in zip(a, b, strict=True):
        assert torch.allclose(loop.state[p]["m"], fast.state[q]["m"], atol=1e-6)
        assert torch.allclose(loop.state[p]["v"], fast.state[q]["v"], atol=1e-6)


def test_foreach_adamw_state_dict_is_interchangeable_with_the_loop_version():
    a, b = _params(1), _params(1)
    fast = AdamW(a, foreach=True)
    for p in a:
        p.grad = torch.ones_like(p)
    fast.step()
    sd = fast.state_dict()
    loop = AdamW(b)  # a loop optimizer can continue from a foreach checkpoint
    loop.load_state_dict(sd)
    for p, q in zip(a, b, strict=True):
        assert torch.equal(fast.state[p]["m"], loop.state[q]["m"])
    assert loop.step_count == 1


@pytest.mark.parametrize("max_norm", [0.5, 1000.0])  # clipped and not clipped
def test_foreach_clip_matches_loop_clip(max_norm):
    a, b = _params(2), _params(2)
    g = torch.Generator().manual_seed(7)
    for p, q in zip(a, b, strict=True):
        grad = 10 * torch.randn(p.shape, generator=g)
        p.grad, q.grad = grad.clone(), grad.clone()
    n1, ok1 = LossScaler(enabled=False).unscale_and_clip(a, max_norm)
    n2, ok2 = LossScaler(enabled=False, foreach=True).unscale_and_clip(b, max_norm)
    assert ok1 and ok2 and n1 == pytest.approx(n2, rel=1e-6)
    for p, q in zip(a, b, strict=True):
        assert torch.allclose(p.grad, q.grad, atol=1e-6)


def test_foreach_clip_detects_overflow_like_the_loop_version():
    ps = _params(3)
    for p in ps:
        p.grad = torch.ones_like(p)
    ps[1].grad[0] = float("inf")
    scaler = LossScaler(enabled=True, init_scale=1024.0, foreach=True)
    _, ok = scaler.unscale_and_clip(ps, 1.0)
    assert not ok and scaler.scale == 512.0 and scaler.skipped_steps == 1


def test_training_with_foreach_follows_the_loop_trajectory(tmp_path, tiny_shards):
    outs = {}
    for name, foreach in (("loop", False), ("foreach", True)):
        cfg = tiny_config(tmp_path / name, run_name=name, max_steps=15)
        cfg = replace(cfg, optim=replace(cfg.optim, foreach=foreach))
        train(cfg, tiny_shards, log=False)
        outs[name] = load_checkpoint(tmp_path / name / name / "last.pt")["model"]
    for k in outs["loop"]:
        assert torch.allclose(outs["loop"][k], outs["foreach"][k], atol=1e-5), k
