"""Model tests (CPU, tiny config): shapes, math properties, equivalences, gradients, overfitting."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tinygpt.config import ModelConfig, load_config  # noqa: E402
from tinygpt.inference import filter_logits, generate, sample_logits  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.model.attention import Attention  # noqa: E402
from tinygpt.model.mlp import SwiGLU  # noqa: E402
from tinygpt.model.norm import RMSNorm  # noqa: E402
from tinygpt.model.rope import RotaryEmbedding  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def tiny_cfg(**kw) -> ModelConfig:
    base = load_config(CONFIGS / "debug_cpu.yaml").model
    return replace(base, **kw) if kw else base


def make_model(seed: int = 0, **kw) -> GPT:
    torch.manual_seed(seed)
    return GPT(tiny_cfg(**kw)).eval()


def rand_ids(cfg: ModelConfig, b: int = 2, t: int = 16, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.vocab_size, (b, t), generator=g)


# ---- RMSNorm ---------------------------------------------------------------------------------


def test_rmsnorm_matches_formula_and_is_scale_invariant():
    norm = RMSNorm(8, eps=1e-6)
    x = torch.randn(3, 5, 8)
    expected = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    assert torch.allclose(norm(x), expected, atol=1e-6)
    assert torch.allclose(norm(10 * x), norm(x), atol=1e-4)


def test_rmsnorm_keeps_dtype_and_survives_fp16_range():
    norm = RMSNorm(8)
    x = (torch.randn(2, 8) * 300).half()  # x² would overflow fp16 without the fp32 upcast
    y = norm(x)
    assert y.dtype == torch.float16 and torch.isfinite(y).all()


# ---- RoPE ------------------------------------------------------------------------------------


def test_rope_preserves_norm_and_position_zero_is_identity():
    rope = RotaryEmbedding(16, 32)
    x = torch.randn(2, 3, 10, 16)
    y = rope(x)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-5)
    assert torch.allclose(y[:, :, 0], x[:, :, 0], atol=1e-6)  # angle 0 → no rotation


def test_rope_scores_depend_only_on_relative_position():
    rope = RotaryEmbedding(16, 64)
    q, k = torch.randn(16), torch.randn(16)

    def score(m, n):
        qm = rope(q.expand(1, 1, 1, 16).clone(), start_pos=m)
        kn = rope(k.expand(1, 1, 1, 16).clone(), start_pos=n)
        return (qm * kn).sum().item()

    assert score(5, 2) == pytest.approx(score(25, 22), abs=1e-4)  # same distance 3
    assert score(5, 2) != pytest.approx(score(5, 3), abs=1e-3)  # different distance


def test_rope_start_pos_equals_slicing_full_sequence():
    rope = RotaryEmbedding(16, 32)
    x = torch.randn(1, 2, 12, 16)
    full = rope(x)
    part = rope(x[:, :, 7:], start_pos=7)
    assert torch.allclose(full[:, :, 7:], part, atol=1e-6)


def test_rope_rejects_positions_beyond_table():
    with pytest.raises(ValueError):
        RotaryEmbedding(16, 8)(torch.randn(1, 1, 9, 16))


# ---- SwiGLU / structure ----------------------------------------------------------------------


def test_swiglu_formula():
    m = SwiGLU(8, 16)
    x = torch.randn(2, 8)
    expected = m.w_down(torch.nn.functional.silu(m.w_gate(x)) * m.w_up(x))
    assert torch.allclose(m(x), expected)


def test_no_biases_anywhere():
    model = make_model()
    assert not [n for n, _ in model.named_parameters() if n.endswith("bias")]


# ---- attention -------------------------------------------------------------------------------


@pytest.mark.parametrize("n_kv_head", [4, 2, 1])  # MHA, GQA, MQA
@pytest.mark.parametrize("qk_norm", [True, False])
def test_manual_attention_equals_sdpa(n_kv_head, qk_norm):
    cfg_m = tiny_cfg(n_kv_head=n_kv_head, qk_norm=qk_norm, attn_impl="manual")
    cfg_s = replace(cfg_m, attn_impl="sdpa")
    torch.manual_seed(0)
    a_manual = Attention(cfg_m)
    a_sdpa = Attention(cfg_s)
    a_sdpa.load_state_dict(a_manual.state_dict())
    rope = RotaryEmbedding(cfg_m.head_dim, cfg_m.seq_len)
    x = torch.randn(2, 20, cfg_m.d_model)
    assert torch.allclose(a_manual(x, rope), a_sdpa(x, rope), atol=1e-5)


def test_whole_model_manual_equals_sdpa():
    m1 = make_model(attn_impl="manual")
    m2 = make_model(attn_impl="sdpa")
    m2.load_state_dict(m1.state_dict())
    ids = rand_ids(m1.cfg)
    assert torch.allclose(m1(ids)[0], m2(ids)[0], atol=1e-5)


def test_attention_is_causal():
    model = make_model()
    ids = rand_ids(model.cfg, b=1, t=20)
    changed = ids.clone()
    changed[0, 12] = (changed[0, 12] + 1) % model.cfg.vocab_size
    a, b = model(ids)[0], model(changed)[0]
    assert torch.allclose(a[:, :12], b[:, :12], atol=1e-6)  # past unaffected by the future
    assert not torch.allclose(a[:, 12:], b[:, 12:], atol=1e-6)  # position 12 onward changes


def test_gqa_kv_projections_are_smaller():
    cfg = tiny_cfg(n_head=4, n_kv_head=2)
    attn = Attention(cfg)
    assert attn.wk.weight.shape[0] == 2 * cfg.head_dim < attn.wq.weight.shape[0]


# ---- full model ------------------------------------------------------------------------------


def test_output_shapes_and_last_only():
    model = make_model()
    ids = rand_ids(model.cfg, b=3, t=10)
    logits, loss = model(ids)
    assert logits.shape == (3, 10, model.cfg.vocab_size) and loss is None
    last, _ = model(ids, last_only=True)
    assert last.shape == (3, 1, model.cfg.vocab_size)
    assert torch.allclose(last[:, 0], logits[:, -1], atol=1e-6)


def test_param_count_matches_config_estimate():
    for kw in [{}, {"tie_embeddings": False}, {"qk_norm": False}, {"n_kv_head": 4}]:
        model = make_model(**kw)
        assert model.num_parameters() == model.cfg.num_params_estimate(), kw


def test_weight_tying_shares_one_tensor():
    tied, untied = make_model(), make_model(tie_embeddings=False)
    assert tied.lm_head.weight is tied.tok_emb.weight
    assert untied.lm_head.weight is not untied.tok_emb.weight
    assert untied.num_parameters() - tied.num_parameters() == tied.cfg.vocab_size * tied.cfg.d_model


def test_init_statistics():
    model = make_model(n_layer=8, d_model=128, n_head=4, n_kv_head=2)
    std = model.cfg.init_std
    assert model.tok_emb.weight.std().item() == pytest.approx(std, rel=0.1)
    assert model.blocks[0].attn.wq.weight.std().item() == pytest.approx(std, rel=0.1)
    res = std / math.sqrt(2 * 8)  # residual projections are scaled down
    assert model.blocks[0].attn.wo.weight.std().item() == pytest.approx(res, rel=0.1)
    assert model.blocks[0].mlp.w_down.weight.std().item() == pytest.approx(res, rel=0.1)
    assert (model.final_norm.weight == 1).all()


def test_initial_loss_is_about_log_vocab():
    model = make_model()
    ids = rand_ids(model.cfg, b=8, t=32)
    targets = rand_ids(model.cfg, b=8, t=32, seed=99)  # independent of the inputs
    # (targets == inputs would score below log V: tied embeddings favour "repeat the input")
    _, loss = model(ids, targets)
    assert loss.item() == pytest.approx(math.log(model.cfg.vocab_size), abs=0.3)


def test_sequence_longer_than_seq_len_is_rejected():
    model = make_model()
    with pytest.raises(ValueError):
        model(torch.zeros(1, model.cfg.seq_len + 1, dtype=torch.long))


def test_gradients_flow_to_every_parameter():
    model = make_model().train()
    ids = rand_ids(model.cfg, b=4, t=24)
    _, loss = model(ids, ids.roll(-1, dims=1))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, f"zero gradient for {name}"


def test_overfit_one_batch():
    # Smoke test for the whole stack: a correct model must memorize 4×32 random tokens.
    # Uses a few lines of hand-written Adam (the project's own AdamW arrives in Phase 4).
    model = make_model(seed=3).train()
    ids = rand_ids(model.cfg, b=4, t=33, seed=5)
    x, y = ids[:, :-1], ids[:, 1:]
    params = list(model.parameters())
    m = [torch.zeros_like(p) for p in params]
    v = [torch.zeros_like(p) for p in params]
    first = None
    for step in range(1, 301):
        _, loss = model(x, y)
        first = first if first is not None else loss.item()
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            for p, mi, vi in zip(params, m, v, strict=True):
                mi.mul_(0.9).add_(p.grad, alpha=0.1)
                vi.mul_(0.95).addcmul_(p.grad, p.grad, value=0.05)
                mh, vh = mi / (1 - 0.9**step), vi / (1 - 0.95**step)
                p.sub_(1e-2 * mh / (vh.sqrt() + 1e-8))
        if loss.item() < 0.05:
            break
    assert first > 5.0 and loss.item() < 0.1, (first, loss.item())


# ---- KV cache + generation -------------------------------------------------------------------


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_cached_logits_equal_full_recompute(impl):
    model = make_model(attn_impl=impl)
    ids = rand_ids(model.cfg, b=2, t=24)
    full, _ = model(ids)

    cache = model.new_cache(batch_size=2)
    pieces = [model(ids[:, :10], cache=cache)[0]]  # prefill 10 tokens
    pieces.append(model(ids[:, 10:15], cache=cache)[0])  # chunked prefill (T > 1 with a past)
    for t in range(15, 24):  # then one token at a time
        pieces.append(model(ids[:, t : t + 1], cache=cache)[0])
    assert cache.length == 24
    assert torch.allclose(torch.cat(pieces, dim=1), full, atol=1e-5)


def test_cache_overflow_is_detected():
    model = make_model()
    cache = model.new_cache(1)
    cache.length = model.cfg.seq_len
    with pytest.raises(ValueError):
        model(torch.zeros(1, 1, dtype=torch.long), cache=cache)


def test_greedy_generation_with_and_without_cache_is_identical():
    model = make_model()
    prompt = rand_ids(model.cfg, b=2, t=8)
    a = generate(model, prompt, 20, temperature=0.0, use_cache=True)
    b = generate(model, prompt, 20, temperature=0.0, use_cache=False)
    assert a.shape == (2, 28) and torch.equal(a, b)
    assert torch.equal(a[:, :8], prompt)


def test_sampled_generation_is_reproducible_and_cache_independent():
    model = make_model()
    prompt = rand_ids(model.cfg, b=2, t=8)

    def run(use_cache, seed):
        g = torch.Generator().manual_seed(seed)
        return generate(
            model, prompt, 16, temperature=0.9, top_k=20, use_cache=use_cache, generator=g
        )

    assert torch.equal(run(True, 7), run(True, 7))
    assert torch.equal(run(True, 7), run(False, 7))
    assert not torch.equal(run(True, 7), run(True, 8))


def test_generation_stops_at_eos_and_pads_finished_rows():
    model = make_model()
    prompt = rand_ids(model.cfg, b=3, t=4)
    greedy = generate(model, prompt, 10, temperature=0.0)
    eos = int(greedy[0, 4])  # the token row 0 emits first: make it the stop token
    out = generate(model, prompt, 10, temperature=0.0, eos_id=eos)
    assert out[0, 4] == eos
    row0_after = out[0, 5:]
    assert (row0_after == eos).all()


def test_generate_rejects_too_long_requests():
    model = make_model()
    with pytest.raises(ValueError):
        generate(model, rand_ids(model.cfg, 1, 60), 10)


def test_kv_cache_size_formula():
    cfg = tiny_cfg()
    model = GPT(cfg)
    cache = model.new_cache(1, dtype=torch.float16)
    assert cache.nbytes == cfg.kv_cache_bytes_per_token(2) * cfg.seq_len
    # GQA with 2 of 4 heads halves the cache vs. MHA
    assert tiny_cfg(n_kv_head=4).kv_cache_bytes_per_token() == 2 * cfg.kv_cache_bytes_per_token()


# ---- sampling --------------------------------------------------------------------------------


def test_greedy_and_top_k_one_pick_argmax():
    logits = torch.randn(4, 50)
    expected = logits.argmax(-1)
    assert torch.equal(sample_logits(logits, temperature=0.0), expected)
    assert torch.equal(sample_logits(logits, temperature=1.0, top_k=1), expected)


def test_top_k_keeps_exactly_k_tokens():
    f = filter_logits(torch.randn(3, 20), top_k=5)
    assert (torch.isfinite(f).sum(-1) == 5).all()


def test_top_p_keeps_smallest_set_reaching_p():
    probs = torch.tensor([[0.5, 0.3, 0.1, 0.06, 0.04]])
    f = filter_logits(probs.log(), top_p=0.7)
    assert torch.isfinite(f).tolist() == [[True, True, False, False, False]]  # 0.5+0.3 >= 0.7
    # tiny p still keeps the single best token
    assert torch.isfinite(filter_logits(probs.log(), top_p=0.01)).sum() == 1


def test_top_p_works_for_unsorted_logits():
    probs = torch.tensor([[0.04, 0.5, 0.06, 0.3, 0.1]])
    f = filter_logits(probs.log(), top_p=0.7)
    assert torch.isfinite(f).tolist() == [[False, True, False, True, False]]


def test_min_p_filters_relative_to_best_token():
    probs = torch.tensor([[0.6, 0.3, 0.09, 0.01]])
    f = filter_logits(probs.log(), min_p=0.2)  # threshold = 0.2 * 0.6 = 0.12
    assert torch.isfinite(f).tolist() == [[True, True, False, False]]


def test_sampling_matches_softmax_distribution():
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    logits = probs.log().expand(20000, 4)
    g = torch.Generator().manual_seed(0)
    samples = sample_logits(logits, temperature=1.0, generator=g)
    freq = torch.bincount(samples, minlength=4) / 20000
    assert torch.allclose(freq, probs, atol=0.02)


def test_temperature_sharpens_and_flattens():
    logits = torch.tensor([[2.0, 1.0, 0.0]]).expand(5000, 3)
    g = torch.Generator().manual_seed(1)
    cold = torch.bincount(sample_logits(logits, 0.3, generator=g), minlength=3)
    hot = torch.bincount(sample_logits(logits, 3.0, generator=g), minlength=3)
    assert cold[0] > hot[0]
