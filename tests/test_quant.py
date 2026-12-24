"""Int8 weight-only quantization (Phase 11): the maths, the model's behaviour, the size."""

from __future__ import annotations

import copy

import pytest

torch = pytest.importorskip("torch")

from test_model import make_model, rand_ids  # noqa: E402
from tinygpt.inference import generate, quantize_model, weight_bytes  # noqa: E402
from tinygpt.inference.quant import QuantLinear, quantize_rows  # noqa: E402


def test_rows_round_trip_within_half_a_step_and_zero_rows_stay_zero():
    w = torch.randn(32, 64) * torch.rand(32, 1) * 3  # rows of very different size
    w[5] = 0
    q, scale = quantize_rows(w)
    assert q.dtype == torch.int8 and q.abs().max() <= 127
    err = (q.float() * scale[:, None] - w).abs()
    assert (err <= scale[:, None] / 2 + 1e-7).all()  # rounding: at most half a quantization step
    assert (q[5] == 0).all()
    assert q.abs().amax(dim=1)[torch.arange(32) != 5].min() == 127  # every row uses its full range


def test_quant_linear_equals_the_matmul_with_the_dequantized_weight():
    lin = torch.nn.Linear(24, 16, bias=False)
    ql = QuantLinear.from_linear(lin)
    x = torch.randn(3, 7, 24)
    assert torch.allclose(ql(x), x @ ql.weight.T, atol=1e-5)
    assert torch.allclose(ql(x), lin(x), atol=0.05 * lin.weight.abs().max().item() * 24**0.5)


def test_quantized_model_stays_close_and_is_about_a_quarter_the_size():
    model = make_model()
    q = quantize_model(copy.deepcopy(model))
    x = rand_ids(model.cfg)
    a, b = model(x)[0], q(x)[0]
    assert torch.allclose(a.softmax(-1), b.softmax(-1), atol=0.02)
    assert weight_bytes(q) < 0.32 * weight_bytes(model)  # int8 + scales + the small float norms
    assert not any(isinstance(p, torch.nn.Parameter) and p.dim() == 2 for p in q.parameters())


def test_quantized_model_generates_with_the_cache_exactly_as_without():
    q = quantize_model(make_model())
    prompt = rand_ids(q.cfg, b=2, t=6)
    with_cache = generate(q, prompt, 8, temperature=0.0)
    without = generate(q, prompt, 8, temperature=0.0, use_cache=False)
    assert torch.equal(with_cache, without)


def test_the_tied_head_is_the_embedding_module_and_stays_shared_when_the_model_is_converted():
    model = make_model()
    assert model.lm_head.weight is model.tok_emb.weight
    q = quantize_model(model)
    assert q.lm_head.emb is q.tok_emb
    q.double()  # converts every float buffer on its own: a shared tensor would be copied twice
    assert q.lm_head.emb.scale.data_ptr() == q.tok_emb.scale.data_ptr()


def test_quantized_model_can_be_cast_to_half_and_still_run():
    q = quantize_model(make_model()).half()
    out = q(rand_ids(q.cfg))[0]
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    assert q.new_cache(2).k.dtype == torch.float16


# ---- fixed-shape decoding (the CUDA graph's reference, run eagerly on the CPU) ---------------
def test_the_fixed_shape_decode_step_writes_the_same_tokens_as_the_normal_cache():
    from tinygpt.inference import GraphDecoder

    for model in (make_model(), quantize_model(make_model())):
        prompt = rand_ids(model.cfg, b=3, t=7)
        reference = generate(model, prompt, 12, temperature=0.0)[:, 7:]
        got = GraphDecoder(model, batch_size=3, use_graph=False).greedy(prompt, 12)
        assert torch.equal(got, reference)


def test_the_fixed_shape_decoder_can_start_a_new_sequence_and_stops_at_seq_len():
    from tinygpt.inference import GraphDecoder

    model = make_model()
    dec = GraphDecoder(model, batch_size=1, use_graph=False)
    a, b = rand_ids(model.cfg, 1, 5, seed=1), rand_ids(model.cfg, 1, 9, seed=2)
    first = dec.greedy(a, 6)
    dec.greedy(b, 6)
    assert torch.equal(dec.greedy(a, 6), first)  # the second sequence left nothing behind
    with pytest.raises(ValueError):
        dec.greedy(rand_ids(model.cfg, 1, model.cfg.seq_len - 1), 4)
