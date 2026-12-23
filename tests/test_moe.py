"""Mixture-of-experts tests (CPU, tiny configs): the batched layer against a plain per-token loop,
the load balancer, gradients, cached decoding, the optimizer split and a short training run."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tinygpt.config import ConfigError, ModelConfig, load_config  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.model.moe import MoE  # noqa: E402
from tinygpt.optim.build import partition_params  # noqa: E402
from tinygpt.training import train  # noqa: E402
from tinygpt.training.checkpoint import load_checkpoint  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def moe_cfg(**kw) -> ModelConfig:
    """8 routed experts (3 per token) of width 16 + a shared one of width 32, on the CPU model."""
    base = load_config(CONFIGS / "debug_cpu.yaml").model
    moe = dict(
        mlp="moe", ffn_dim=None, moe_n_routed=8, moe_top_k=3, moe_expert_dim=16, moe_shared_dim=32
    )
    return replace(base, **{**moe, **kw})


def reference(moe: MoE, x: torch.Tensor, cap: int) -> torch.Tensor:
    """The layer written the way its definition reads: visit the tokens in order, send each to its
    chosen experts with the gate weights, and skip an assignment once the expert has `cap` ahead."""
    xf = x.reshape(-1, x.size(-1))
    idx, gate = moe.route(xf)
    arrived = [0] * moe.n_routed
    rows = []
    for t in range(xf.size(0)):
        y = moe.shared(xf[t]) if moe.shared is not None else torch.zeros_like(xf[t])
        for j in range(moe.top_k):
            e = int(idx[t, j])
            if arrived[e] < cap:
                y = y + gate[t, j] * moe.experts[e](xf[t])
            arrived[e] += 1  # a dropped assignment still took its place in the queue
        rows.append(y)
    return torch.stack(rows).view_as(x)


def test_batched_layer_equals_the_per_token_loop_with_and_without_drops():
    torch.manual_seed(0)
    moe = MoE(moe_cfg(moe_capacity_factor=0.5))  # tight: a training pass must drop assignments
    with torch.no_grad():
        moe.bias.copy_(0.05 * torch.randn(8))  # the bias steers the choice, not the gate values
    x = torch.randn(2, 10, 64)
    n = 20

    moe.eval()  # evaluation: capacity = every token, nothing dropped
    assert moe.capacity(n) == n
    assert torch.allclose(moe(x), reference(moe, x, cap=n), atol=1e-5)

    moe.train()
    cap = moe.capacity(n)  # ceil(0.5 * 20 * 3 / 8) = 4 slots per expert
    assert cap == 4
    assert torch.allclose(moe(x), reference(moe, x, cap=cap), atol=1e-5)
    demand = torch.bincount(moe.route(x.reshape(-1, 64))[0].flatten(), minlength=8)
    assert torch.equal(moe.load.long(), demand)  # the counters see what was asked for ...
    assert int(moe.dropped) == int((demand - cap).clamp(min=0).sum()) > 0  # ... and what overflowed


def test_evaluation_never_drops_even_if_every_token_wants_the_same_experts():
    torch.manual_seed(1)
    moe = MoE(moe_cfg()).eval()
    with torch.no_grad():
        moe.bias[:3] = 100.0  # every token is sent to experts 0, 1 and 2
    x = torch.randn(3, 8, 64)
    assert torch.allclose(moe(x), reference(moe, x, cap=24), atol=1e-5)


def test_load_balancing_bias_undoes_an_imposed_imbalance():
    torch.manual_seed(2)
    moe = MoE(moe_cfg(moe_bias_rate=0.005)).train()
    x = torch.randn(4, 64, 64)  # 256 tokens: a fair share is 96 of the 768 assignments
    with torch.no_grad():
        moe.bias[0] = 0.3  # expert 0 is now picked far more often than its share
    ratios = []
    for _ in range(100):
        moe(x)
        ratios.append(float(moe.load.max() / moe.load.mean()))
        moe.update_bias(moe.load)
        moe.load.zero_()
    assert ratios[0] > 2.0  # the busiest expert starts at over twice its fair share ...
    assert sum(ratios[-10:]) / 10 < 1.15  # ... and ends within 15% of it
    assert moe.bias[0] - moe.bias[1:].mean() < 0.2  # by the bias gap closing, not by chance


def test_gradients_reach_router_experts_and_shared_but_not_the_bias():
    torch.manual_seed(3)
    model = GPT(moe_cfg()).train()
    ids = torch.randint(0, model.cfg.vocab_size, (4, 32))
    _, loss = model(ids, ids.roll(-1, dims=1))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"zero gradient for {name}"
    assert not any(n.endswith(".bias") for n, _ in model.named_parameters())  # not a weight
    assert all(m.bias.grad is None for m in model.moe_layers())


def test_parameter_counts_and_the_active_width_label():
    cfg = moe_cfg()
    model = GPT(cfg)
    assert cfg.ffn_dim == 32 + 3 * 16  # the hidden width one token passes through
    assert model.num_parameters() == cfg.num_params_estimate()
    assert model.num_active_parameters() == cfg.num_active_params_estimate()
    idle = cfg.n_layer * (8 - 3) * 3 * cfg.d_model * 16  # the routed experts a token skips
    assert model.num_parameters() - model.num_active_parameters() == idle
    dense = GPT(replace(cfg, mlp="swiglu", ffn_dim=None))  # no MoE: nothing is idle
    assert dense.num_active_parameters() == dense.num_parameters()
    with pytest.raises(ConfigError):
        ModelConfig(mlp="moe", moe_n_routed=4, moe_top_k=5)


def test_cached_decoding_equals_a_full_forward_pass():
    torch.manual_seed(4)
    model = GPT(moe_cfg()).eval()
    ids = torch.randint(0, model.cfg.vocab_size, (2, 24))
    full, _ = model(ids)
    cache = model.new_cache(batch_size=2)
    pieces = [model(ids[:, :10], cache=cache)[0]]
    pieces += [model(ids[:, t : t + 1], cache=cache)[0] for t in range(10, 24)]
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5)  # needs a dropless eval


def test_router_stays_on_adamw_and_every_expert_matrix_goes_to_muon():
    model = GPT(moe_cfg())
    muon, adam_decay, _ = partition_params(model)
    muon_ids, adam_ids = {id(p) for p in muon}, {id(p) for p in adam_decay}
    for name, p in model.named_parameters():
        if name.endswith("mlp.router.weight"):
            assert id(p) in adam_ids, name
        if ".experts." in name or ".shared." in name:
            assert id(p) in muon_ids, name
    assert id(model.tok_emb.weight) in adam_ids  # unchanged: the embedding stays on AdamW


def test_training_with_moe_logs_balances_and_resumes_bit_exactly(tmp_path, tiny_shards):
    from test_training import tiny_config

    def make(out: Path, **kw):
        cfg = tiny_config(out, **kw)
        model = replace(
            cfg.model, mlp="moe", ffn_dim=None, moe_n_routed=4, moe_top_k=2, moe_expert_dim=16,
            moe_shared_dim=16, moe_bias_rate=0.01,
        )  # fmt: skip
        return replace(
            cfg, model=model, optim=replace(cfg.optim, name="muon", muon_lr=0.02, foreach=True)
        )

    straight = make(tmp_path / "a", run_name="straight", max_steps=12)
    train(straight, tiny_shards, log=True)
    split = make(tmp_path / "b", run_name="split", max_steps=12)
    train(replace(split, train=replace(split.train, max_steps=6)), tiny_shards, log=False)
    train(split, tiny_shards, log=False)  # resumes at step 6

    a = load_checkpoint(tmp_path / "a" / "straight" / "last.pt")["model"]
    b = load_checkpoint(tmp_path / "b" / "split" / "last.pt")["model"]
    for k in a:
        assert torch.equal(a[k], b[k]), k  # weights AND the balancing biases, bit for bit
    assert any(a[k].abs().sum() > 0 for k in a if k.endswith("mlp.bias"))  # the balancer moved

    run = tmp_path / "a" / "straight"
    rows = list(csv.DictReader(open(run / "metrics.csv", newline="")))  # noqa: SIM115
    logged = [r for r in rows if r["moe_max_load"]]
    assert logged and all(float(r["moe_max_load"]) >= 1.0 for r in logged)
    result = json.loads((run / "result.json").read_text())
    assert result["active_params"] < result["params"] and result["moe_drop"] < 0.5
