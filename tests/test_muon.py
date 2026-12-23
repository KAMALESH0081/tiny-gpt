"""Muon + hybrid optimizer tests (Phase 6, CPU): numerics, oracle agreement, fast path, resume."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from test_model import make_model  # noqa: E402
from test_training import tiny_config  # noqa: E402
from tinygpt.optim import (  # noqa: E402
    AdamW,
    HybridOptimizer,
    Muon,
    build_optimizer,
    newton_schulz,
    partition_params,
)
from tinygpt.optim.muon import CUBIC, QUINTIC, update_scale  # noqa: E402
from tinygpt.training import train  # noqa: E402
from tinygpt.training.checkpoint import load_checkpoint  # noqa: E402


def _polar_factor(g: torch.Tensor) -> torch.Tensor:
    """Exact U V^T from the SVD (the thing Newton-Schulz approximates), in float64."""
    u, _, vh = torch.linalg.svd(g.double(), full_matrices=False)
    return u @ vh


# ---- Newton-Schulz ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(6, 10), (10, 6), (24, 96), (96, 24)])
def test_textbook_newton_schulz_converges_to_the_svd_polar_factor(shape):
    # The classic cubic iteration converges to exactly U V^T, so it validates our transposes and
    # normalisation against an independent oracle (the SVD).
    g = torch.randn(*shape, generator=torch.Generator().manual_seed(0))
    out = newton_schulz(g, steps=25, coefficients=CUBIC)
    ref = _polar_factor(g)
    assert (out.double() - ref).norm() / ref.norm() < 1e-4


@pytest.mark.parametrize("shape", [(64, 256), (256, 64), (128, 384), (384, 128)])
def test_tuned_quintic_lands_singular_values_in_its_band(shape):
    # Jordan's polynomial trades exactness for speed: after 5 steps the singular values sit in
    # roughly [0.68, 1.13] instead of at 1. (A near-square Gaussian keeps singular values ~0.04:
    # its smallest ones start too small for 5 steps, which the docs discuss.)
    g = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    s = torch.linalg.svdvals(newton_schulz(g, steps=5, coefficients=QUINTIC).double())
    assert s.min() > 0.6 and s.max() < 1.25


def test_newton_schulz_orientation_scale_batching_and_zero():
    g = torch.randn(40, 100, generator=torch.Generator().manual_seed(2))
    a = newton_schulz(g)
    assert torch.allclose(a, newton_schulz(g.T.contiguous()).T, atol=1e-5)  # tall == wide path
    assert torch.allclose(a, newton_schulz(100 * g), atol=1e-5)  # only the direction matters
    stack = torch.randn(3, 40, 100, generator=torch.Generator().manual_seed(3))
    batched = newton_schulz(stack)
    for i in range(3):
        assert torch.allclose(batched[i], newton_schulz(stack[i]), atol=1e-6)
    assert newton_schulz(torch.zeros(5, 7)).abs().max() == 0  # no NaN from 0 / 0
    with pytest.raises(ValueError, match="matrix"):
        newton_schulz(torch.zeros(5))


@pytest.mark.parametrize("dtype, min_cos", [(torch.float16, 0.99999), (torch.bfloat16, 0.999)])
def test_low_precision_newton_schulz_stays_close_to_fp32(dtype, min_cos):
    g = torch.randn(128, 384, generator=torch.Generator().manual_seed(4))
    ref, low = newton_schulz(g), newton_schulz(g, dtype=dtype)
    assert low.dtype == g.dtype  # the update itself is applied in the parameter's dtype
    cos = torch.nn.functional.cosine_similarity(low.flatten(), ref.flatten(), dim=0)
    assert cos > min_cos


def test_update_scale_formulas():
    assert update_scale((384, 384), "spectral") == 1.0
    assert update_scale((128, 384), "spectral") == 1.0  # wide: clamped at 1
    assert update_scale((1024, 384), "spectral") == pytest.approx(math.sqrt(1024 / 384))
    assert update_scale((384, 1024), "rms") == pytest.approx(0.2 * math.sqrt(1024))
    with pytest.raises(ValueError, match="scale mode"):
        update_scale((2, 2), "banana")


# ---- the optimizer ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale, adjust", [("spectral", None), ("rms", "match_rms_adamw")])
def test_muon_matches_the_torch_oracle(scale, adjust):
    # torch.optim.Muon is used ONLY here, as an independent oracle (like torch's AdamW is). It runs
    # its Newton-Schulz in bf16, so ours does too for this comparison; what is checked is the rest:
    # momentum, Nesterov, the shape scale, decoupled weight decay and the sign of the step.
    if not hasattr(torch.optim, "Muon"):
        pytest.skip("this torch has no torch.optim.Muon")
    g = torch.Generator().manual_seed(5)
    w0 = torch.randn(48, 80, generator=g)
    mine, ref = torch.nn.Parameter(w0.clone()), torch.nn.Parameter(w0.clone())
    ours = Muon([mine], lr=0.02, weight_decay=0.1, scale=scale, ns_dtype=torch.bfloat16)
    oracle = torch.optim.Muon([ref], lr=0.02, weight_decay=0.1, adjust_lr_fn=adjust)
    for _ in range(5):
        grad = torch.randn(48, 80, generator=g)
        mine.grad, ref.grad = grad.clone(), grad.clone()
        ours.step()
        oracle.step()
    moved = (ref - w0).norm()
    assert (mine - ref).norm() / moved < 0.03  # a wrong convention would be off by 10% or more


def _mixed_params(seed: int):
    g = torch.Generator().manual_seed(seed)
    shapes = [(12, 20), (12, 20), (20, 12), (8, 8), (8, 8), (30, 10)]  # wide, tall, repeated shapes
    return [torch.nn.Parameter(torch.randn(*s, generator=g)) for s in shapes]


def test_foreach_fast_path_matches_the_readable_loop():
    a, b = _mixed_params(0), _mixed_params(0)
    kw = dict(lr=0.02, weight_decay=0.1)
    loop, fast = Muon(a, foreach=False, **kw), Muon(b, foreach=True, **kw)
    for step in range(6):
        g = torch.Generator().manual_seed(100 + step)
        for p, q in zip(a, b, strict=True):
            grad = torch.randn(p.shape, generator=g)
            p.grad, q.grad = grad.clone(), grad.clone()
        loop.step()
        fast.step()
    for p, q in zip(a, b, strict=True):
        assert torch.allclose(p, q, atol=1e-5)
        assert torch.allclose(loop.state[p]["momentum"], fast.state[q]["momentum"], atol=1e-6)


def test_muon_step_does_not_depend_on_the_gradient_size():
    a, b = _mixed_params(1), _mixed_params(1)
    oa, ob = Muon(a, lr=0.05), Muon(b, lr=0.05)
    for p, q in zip(a, b, strict=True):
        grad = torch.randn(p.shape, generator=torch.Generator().manual_seed(7))
        p.grad, q.grad = grad.clone(), 1000 * grad
    oa.step()
    ob.step()
    for p, q in zip(a, b, strict=True):
        assert torch.allclose(p, q, atol=1e-5)  # the update was normalised away


def test_muon_weight_decay_is_decoupled_and_zero_gradient_does_not_move_weights():
    p = torch.nn.Parameter(torch.ones(4, 6))
    p.grad = torch.zeros_like(p)
    Muon([p], lr=0.1, weight_decay=0.5).step()
    assert torch.allclose(p, torch.full((4, 6), 1 - 0.1 * 0.5))  # only the decay acted


def test_muon_rejects_vectors():
    with pytest.raises(ValueError, match="2-D"):
        Muon([torch.nn.Parameter(torch.zeros(5))])


def test_muon_minimizes_a_matrix_regression():
    # min_W ||W - T||_F^2 with a linearly decaying lr: the final error is tiny.
    g = torch.Generator().manual_seed(8)
    target = torch.randn(10, 16, generator=g)
    w = torch.nn.Parameter(torch.zeros(10, 16))
    opt = Muon([w], lr=0.05, momentum=0.9)
    steps = 400
    for t in range(steps):
        opt.param_groups[0]["lr"] = 0.05 * (1 - t / steps)
        w.grad = 2 * (w.detach() - target)
        opt.step()
    assert (w - target).norm() / target.norm() < 0.05


def test_muon_state_dict_roundtrip_continues_the_same_trajectory():
    a, b = _mixed_params(2), _mixed_params(2)
    straight, first = Muon(a, lr=0.02), Muon(b, lr=0.02)

    def grads(step: int):
        g = torch.Generator().manual_seed(500 + step)
        return [torch.randn(p.shape, generator=g) for p in a]

    for step in range(8):
        for p, gr in zip(a, grads(step), strict=True):
            p.grad = gr.clone()
        straight.step()
    for step in range(4):
        for p, gr in zip(b, grads(step), strict=True):
            p.grad = gr.clone()
        first.step()
    resumed_params = [torch.nn.Parameter(p.detach().clone()) for p in b]
    resumed = Muon(resumed_params, lr=0.02)
    resumed.load_state_dict(first.state_dict())
    for step in range(4, 8):
        for p, gr in zip(resumed_params, grads(step), strict=True):
            p.grad = gr.clone()
        resumed.step()
    for p, q in zip(a, resumed_params, strict=True):
        assert torch.equal(p, q)  # bit-exact, like the AdamW resume


# ---- which parameters go where ---------------------------------------------------------------


@pytest.mark.parametrize("tie", [True, False])
def test_partition_gives_only_hidden_matrices_to_muon(tie):
    model = make_model(tie_embeddings=tie)
    muon, adam_decay, adam_plain = partition_params(model)
    n_layer = model.cfg.n_layer
    assert len(muon) == 7 * n_layer  # q, k, v, o + gate, up, down per block
    assert all(p.ndim == 2 for p in muon) and all(p.ndim == 1 for p in adam_plain)
    muon_ids = {id(p) for p in muon}
    assert id(model.tok_emb.weight) not in muon_ids and id(model.lm_head.weight) not in muon_ids
    assert len(adam_decay) == (1 if tie else 2)  # embedding (+ the separate head)
    everything = [*muon, *adam_decay, *adam_plain]
    assert len({id(p) for p in everything}) == len(everything)  # no parameter twice
    assert sum(p.numel() for p in everything) == model.num_parameters()  # none left out


def test_build_optimizer_selects_by_config():
    model = make_model()
    cfg = tiny_config(None).optim
    assert isinstance(build_optimizer(model, cfg), AdamW)
    hybrid = build_optimizer(model, replace(cfg, name="muon", muon_lr=0.02, lr=3e-3))
    assert isinstance(hybrid, HybridOptimizer)
    lrs = [g["lr"] for g in hybrid.param_groups]
    assert lrs == [0.02, 3e-3, 3e-3]  # matrices at muon_lr, embedding and gains at lr
    wds = [g["weight_decay"] for g in hybrid.param_groups]
    assert wds == [0.1, 0.1, 0.0]  # no decay on the norm gains


def test_hybrid_state_dict_roundtrip_and_clear_error_for_an_adamw_checkpoint():
    cfg = replace(tiny_config(None).optim, name="muon")

    def stepped():
        model = make_model()
        opt = build_optimizer(model, cfg)
        for p in model.parameters():
            p.grad = torch.randn_like(p)
        opt.step()
        return model, opt

    _, opt = stepped()
    fresh = build_optimizer(make_model(), cfg)
    fresh.load_state_dict(opt.state_dict())
    assert fresh.muon.step_count == fresh.adamw.step_count == 1
    adamw_only = build_optimizer(make_model(), tiny_config(None).optim)
    with pytest.raises(ValueError, match="plain AdamW"):
        fresh.load_state_dict(adamw_only.state_dict())


# ---- inside the trainer ----------------------------------------------------------------------


def _muon_config(tmp_path, **train_kw):
    cfg = tiny_config(tmp_path, **train_kw)
    return replace(cfg, optim=replace(cfg.optim, name="muon", muon_lr=0.02, lr=3e-3))


def test_training_with_muon_reduces_loss_and_groups_follow_their_own_peak(tmp_path, tiny_shards):
    cfg = _muon_config(tmp_path, max_steps=60)
    out = train(cfg, tiny_shards, log=False)
    assert out["losses"][-1][1] < out["losses"][0][1] - 1.0  # ln(320) = 5.77 -> clearly learning
    ck = load_checkpoint(tmp_path / cfg.train.run_name / "last.pt")
    muon_group = ck["optimizer"]["muon"]["groups"][0]
    adam_groups = ck["optimizer"]["adamw"]["groups"]
    # decay_frac = 0 -> constant after warmup, so each group sits exactly at its own peak
    assert muon_group["lr"] == pytest.approx(0.02)
    assert all(g["lr"] == pytest.approx(3e-3) for g in adam_groups)


def test_muon_resume_is_bit_exact(tmp_path, tiny_shards):
    straight = _muon_config(tmp_path / "a", run_name="straight")
    train(straight, tiny_shards, log=False)
    split = _muon_config(tmp_path / "b", run_name="split")
    train(replace(split, train=replace(split.train, max_steps=10)), tiny_shards, log=False)
    train(split, tiny_shards, log=False)  # resumes from step 10 and runs to 20
    a = load_checkpoint(tmp_path / "a" / "straight" / "last.pt")
    b = load_checkpoint(tmp_path / "b" / "split" / "last.pt")
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k


def test_muon_foreach_trainer_follows_the_loop_trajectory(tmp_path, tiny_shards):
    outs = {}
    for name, foreach in (("loop", False), ("fast", True)):
        cfg = _muon_config(tmp_path / name, run_name=name, max_steps=12)
        cfg = replace(cfg, optim=replace(cfg.optim, foreach=foreach))
        train(cfg, tiny_shards, log=False)
        outs[name] = load_checkpoint(tmp_path / name / name / "last.pt")["model"]
    for k in outs["loop"]:
        assert torch.allclose(outs["loop"][k], outs["fast"][k], atol=1e-4), k
