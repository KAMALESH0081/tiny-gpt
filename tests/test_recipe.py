"""Phase 6 recipe flags (CPU): decay shapes, soft-capping, ReLU², zero-init head, snapshots."""

from __future__ import annotations

import itertools
import json
import math
import shutil
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402

from test_model import CONFIGS, make_model, rand_ids, tiny_cfg  # noqa: E402
from test_training import tiny_config  # noqa: E402
from tinygpt.config import ConfigError, ModelConfig, OptimConfig, load_config  # noqa: E402
from tinygpt.data.loader import TokenShards  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.model.loss import chunked_cross_entropy, softcap_logits  # noqa: E402
from tinygpt.model.mlp import ReLU2MLP  # noqa: E402
from tinygpt.optim import lr_at  # noqa: E402
from tinygpt.optim.schedules import decay_fraction  # noqa: E402
from tinygpt.training import train  # noqa: E402
from tinygpt.training.checkpoint import load_checkpoint  # noqa: E402
from tinygpt.training.trainer import evaluate  # noqa: E402

# ---- WSD decay shapes ------------------------------------------------------------------------


def test_decay_fraction_shapes_agree_at_the_ends_and_differ_in_between():
    for shape in ("linear", "sqrt", "cosine"):
        assert decay_fraction(0.0, shape) == pytest.approx(0.0)
        assert decay_fraction(1.0, shape) == pytest.approx(1.0)
    # a quarter of the way in: sqrt has moved furthest, cosine least
    assert decay_fraction(0.25, "sqrt") == pytest.approx(0.5)
    assert decay_fraction(0.25, "linear") == pytest.approx(0.25)
    assert decay_fraction(0.25, "cosine") == pytest.approx(0.5 * (1 - math.cos(math.pi / 4)))
    quarter = {s: decay_fraction(0.25, s) for s in ("sqrt", "linear", "cosine")}
    assert quarter["sqrt"] > quarter["linear"] > quarter["cosine"]


@pytest.mark.parametrize("shape", ["linear", "sqrt", "cosine"])
def test_wsd_stable_phase_ignores_the_decay_shape_and_the_decay_is_continuous(shape):
    cfg = OptimConfig(
        lr=1.0, schedule="wsd", warmup_steps=10, decay_frac=0.2, decay_shape=shape, min_lr_ratio=0.1
    )
    n = 100
    lrs = [lr_at(s, cfg, n) for s in range(n)]
    assert all(lr == 1.0 for lr in lrs[10:80])  # the plateau does not know about the shape
    assert lrs[80] == pytest.approx(1.0)  # no jump where the decay begins
    assert all(a >= b for a, b in itertools.pairwise(lrs[80:]))  # never goes back up
    assert lr_at(n, cfg, n) == pytest.approx(0.1)  # reaches the floor at the very end


# ---- logit soft-capping ----------------------------------------------------------------------


def test_softcap_is_identity_for_small_logits_and_bounded_for_large_ones():
    x = torch.linspace(-0.5, 0.5, 11)
    assert torch.allclose(softcap_logits(x, 30.0), x, atol=1e-4)
    big = torch.tensor([-1e4, -50.0, 0.0, 50.0, 1e4])
    capped = softcap_logits(big, 30.0)
    assert capped.abs().max() <= 30.0 and capped[2] == 0
    assert torch.equal(softcap_logits(big, 0.0), big)  # cap = 0 means off


def test_softcap_bounds_the_models_logits_and_gradients_still_flow():
    model = make_model(logit_softcap=5.0).train()
    with torch.no_grad():
        model.tok_emb.weight.mul_(100)  # tied head: this inflates the logits ~100x
    ids = rand_ids(model.cfg)
    logits, loss = model(ids, ids.roll(-1, 1))
    assert logits.abs().max() <= 5.0
    uncapped = make_model().train()
    with torch.no_grad():
        uncapped.tok_emb.weight.mul_(100)
    assert uncapped(ids)[0].abs().max() > 5.0  # so the cap really is what held them back
    loss.backward()
    grad = model.tok_emb.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("chunk", [5, 16, 64])
def test_chunked_loss_with_softcap_matches_the_plain_loss_and_gradients(chunk):
    g = torch.Generator().manual_seed(3)
    h = torch.randn(40, 12, generator=g, requires_grad=True)
    w = torch.randn(30, 12, generator=g, requires_grad=True)
    t = torch.randint(0, 30, (40,), generator=g)
    cap = 3.0
    ref = F.cross_entropy(cap * torch.tanh((h @ w.T) / cap), t)
    ref.backward()
    gh, gw = h.grad.clone(), w.grad.clone()
    h.grad = w.grad = None
    out = chunked_cross_entropy(h, w, t, chunk, softcap=cap)
    out.backward()
    assert out.item() == pytest.approx(ref.item(), abs=1e-5)
    assert torch.allclose(h.grad, gh, atol=1e-5) and torch.allclose(w.grad, gw, atol=1e-5)


def test_model_loss_with_softcap_is_the_same_chunked_or_not():
    plain = make_model(seed=5, logit_softcap=4.0, z_loss=1e-2).train()
    chunked = make_model(seed=5, logit_softcap=4.0, z_loss=1e-2, ce_chunk_tokens=7).train()
    ids = rand_ids(plain.cfg)
    assert plain(ids, ids.roll(-1, 1))[1].item() == pytest.approx(
        chunked(ids, ids.roll(-1, 1))[1].item(), abs=1e-5
    )


# ---- ReLU² MLP -------------------------------------------------------------------------------


def test_relu2_mlp_matches_its_formula():
    m = ReLU2MLP(8, 16)
    x = torch.randn(3, 8)
    assert torch.allclose(m(x), m.w_down(torch.relu(m.w_up(x)) ** 2), atol=1e-6)


def test_relu2_model_counts_parameters_and_scales_its_residual_projection():
    model = make_model(mlp="relu2", n_layer=8, d_model=128, n_head=4, n_kv_head=2)
    assert model.num_parameters() == model.cfg.num_params_estimate()
    assert not hasattr(model.blocks[0].mlp, "w_gate")  # two matrices, not three
    res = model.cfg.init_std / math.sqrt(2 * 8)
    assert model.blocks[0].mlp.w_down.weight.std().item() == pytest.approx(res, rel=0.1)


def test_relu2_can_be_matched_to_swiglu_in_parameters():
    # The base width gives equal counts by default (3 x 1024 == 2 x 1536); at width 128 the
    # SwiGLU hidden size is rounded UP to a multiple of 64, so the ablation sets ffn_dim by hand.
    kw = dict(d_model=128, n_layer=8, n_head=2, n_kv_head=1)
    assert ModelConfig(mlp="relu2").num_params_estimate() == ModelConfig().num_params_estimate()
    swiglu = ModelConfig(**kw)
    matched = ModelConfig(mlp="relu2", ffn_dim=576, **kw)
    assert matched.num_params_estimate() == swiglu.num_params_estimate()


# ---- untied, zero-initialised head -----------------------------------------------------------


def test_zero_init_head_starts_at_log_vocab_and_the_body_wakes_up_after_one_step():
    model = make_model(tie_embeddings=False, head_zero_init=True).train()
    ids = rand_ids(model.cfg, b=4, t=16)
    logits, loss = model(ids, ids.roll(-1, 1))
    assert (logits == 0).all()
    assert loss.item() == pytest.approx(math.log(model.cfg.vocab_size), abs=1e-5)
    loss.backward()
    assert model.lm_head.weight.grad.abs().sum() > 0  # the head learns first
    body = [p for n, p in model.named_parameters() if not n.startswith("lm_head")]
    # zero readout: no learning signal flows back into the body at step 0
    assert all(p.grad is None or p.grad.abs().max() == 0 for p in body)
    with torch.no_grad():
        model.lm_head.weight -= 0.5 * model.lm_head.weight.grad
    model.zero_grad()
    model(ids, ids.roll(-1, 1))[1].backward()
    assert model.blocks[0].attn.wq.weight.grad.abs().max() > 0  # now the body gets gradient too


def test_flag_validation():
    with pytest.raises(ConfigError, match="head_zero_init"):
        ModelConfig(head_zero_init=True)  # tied by default
    with pytest.raises(ConfigError, match="logit_softcap"):
        ModelConfig(logit_softcap=-1.0)
    with pytest.raises(ConfigError, match="mlp"):
        load_config(overrides=["model.mlp=gelu"])
    with pytest.raises(ConfigError, match="muon_momentum"):
        OptimConfig(muon_momentum=1.0)
    with pytest.raises(ConfigError, match="snapshot_steps"):
        load_config(overrides=["train.snapshot_steps=[0, 5]"])
    # ffn_dim is derived from d_model and mlp when the config is BUILT (YAML + overrides), so the
    # sweeps, which use overrides, get 4 x d_model for relu2. (dataclasses.replace on an already
    # built config keeps the old ffn_dim: that is a gotcha for test code, not for the CLI.)
    assert load_config(CONFIGS / "debug_cpu.yaml", ["model.mlp=relu2"]).model.ffn_dim == 256
    assert load_config(CONFIGS / "debug_cpu.yaml").model.ffn_dim == 192  # SwiGLU: 8/3 x 64 -> 192
    assert tiny_cfg().mlp == "swiglu"


# ---- trainer: snapshots, branching, result.json, full validation -----------------------------


def test_wsd_branch_from_a_stable_snapshot_equals_the_straight_run(tmp_path, tiny_shards):
    """The reason WSD is in the project: one constant-LR run, then cheap decays branched off it."""

    def with_decay(cfg, frac, shape="sqrt"):
        return replace(cfg, optim=replace(cfg.optim, decay_frac=frac, decay_shape=shape))

    straight = with_decay(tiny_config(tmp_path / "a", run_name="straight"), 0.5)
    train(straight, tiny_shards, log=False)

    stable = with_decay(
        tiny_config(tmp_path / "s", run_name="stable", max_steps=10, snapshot_steps=[10]), 0.0
    )
    train(stable, tiny_shards, log=False)
    snap = tmp_path / "s" / "stable" / "snap_10.pt"
    assert snap.exists() and load_checkpoint(snap)["step"] == 10

    (tmp_path / "b" / "branch").mkdir(parents=True)
    shutil.copy(snap, tmp_path / "b" / "branch" / "last.pt")  # the decay starts from the snapshot
    train(with_decay(tiny_config(tmp_path / "b", run_name="branch"), 0.5), tiny_shards, log=False)

    a = load_checkpoint(tmp_path / "a" / "straight" / "last.pt")["model"]
    b = load_checkpoint(tmp_path / "b" / "branch" / "last.pt")["model"]
    for k in a:
        assert torch.equal(a[k], b[k]), k  # same plateau, same decay -> the same model, bit for bit


def test_result_json_summarises_a_finished_run_and_flags_an_unfinished_one(tmp_path, tiny_shards):
    cfg = tiny_config(tmp_path, run_name="done")
    out = train(cfg, tiny_shards, log=False)
    res = json.loads((tmp_path / "done" / "result.json").read_text())
    assert res["finished"] and res["step"] == 20 and res["tokens"] == 20 * cfg.tokens_per_step
    assert res["final_val_bpb"] == pytest.approx(out["val"][-1][2])
    assert res["best_val_bpb"] <= res["final_val_bpb"] and not res["diverged"]
    assert res["params"] == GPT(cfg.model).num_parameters() and res["tokens_per_sec"] > 0
    assert [row[0] for row in res["val_curve"]] == [10, 20]

    cut = tiny_config(tmp_path, run_name="cut", max_minutes=1e-9)  # stops after one step
    train(cut, tiny_shards, log=False)
    assert json.loads((tmp_path / "cut" / "result.json").read_text())["finished"] is False


def test_eval_steps_zero_means_the_whole_validation_set(tmp_path, tiny_shards):
    cfg = tiny_config(tmp_path)
    val = TokenShards(tiny_shards, "val")
    n_batches = len(list(val.eval_batches(cfg.train.micro_batch_size, cfg.model.seq_len)))
    assert n_batches > 2  # otherwise this test could not tell "all" from "a few"
    torch.manual_seed(0)
    model = GPT(cfg.model)

    def loss_with(steps):
        c = replace(cfg, train=replace(cfg.train, eval_steps=steps))
        return evaluate(model, val, c, torch.device("cpu"), None)

    assert loss_with(0) == pytest.approx(loss_with(10_000))  # more than exist = all of them
    assert loss_with(0) != pytest.approx(loss_with(1), abs=1e-6)  # one batch is a different number
