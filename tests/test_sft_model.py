"""Model support for supervised fine-tuning (Phase 9): masked loss and packed rows.

Two things must hold, and everything else in SFT rests on them:
  1. a masked target costs nothing and the loss is the mean over the targets that count;
  2. a row holding several conversations gives each of them exactly the logits it would get alone.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from tinygpt.config import load_config  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.model.attention import segment_causal_mask, segment_positions  # noqa: E402
from tinygpt.model.loss import IGNORE_INDEX, chunked_cross_entropy, masked_cross_entropy  # noqa: E402
from tinygpt.model.rope import RotaryEmbedding  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SEG = [1, 1, 1, 2, 2, 3, 0, 0]  # three conversations of lengths 3, 2, 1, then two pad slots


def make_model(seed=0, **kw) -> GPT:
    torch.manual_seed(seed)
    cfg = replace(load_config(CONFIGS / "debug_cpu.yaml").model, **kw)
    return GPT(cfg).eval()


# ------------------------------------------------------------------ masked loss
def test_loss_is_the_mean_over_the_targets_that_count():
    torch.manual_seed(0)
    logits = torch.randn(2, 6, 20)
    t = torch.randint(0, 20, (2, 6))
    t[0, :4] = IGNORE_INDEX
    t[1, 2] = IGNORE_INDEX
    keep = t != IGNORE_INDEX
    want = F.cross_entropy(logits[keep], t[keep])  # only the 7 real targets
    assert keep.sum() == 7
    assert torch.allclose(masked_cross_entropy(logits, t), want, atol=1e-6)


def test_masked_positions_get_no_gradient_and_all_masked_is_zero_not_nan():
    logits = torch.randn(1, 5, 9, requires_grad=True)
    t = torch.tensor([[3, IGNORE_INDEX, 1, IGNORE_INDEX, IGNORE_INDEX]])
    masked_cross_entropy(logits, t, z_loss=1e-2).backward()
    assert logits.grad[0, [1, 3, 4]].abs().sum() == 0  # no gradient where the target is ignored
    assert logits.grad[0, [0, 2]].abs().sum() > 0
    none = torch.full((1, 5), IGNORE_INDEX)
    z = masked_cross_entropy(torch.randn(1, 5, 9), none, z_loss=1e-2)
    assert z == 0 and torch.isfinite(z)


def test_z_loss_counts_only_the_positions_that_count():
    torch.manual_seed(1)
    logits = torch.randn(1, 8, 12) * 5
    t = torch.randint(0, 12, (1, 8))
    t[0, 4:] = IGNORE_INDEX
    a = masked_cross_entropy(logits, t, z_loss=0.05)
    b = masked_cross_entropy(logits[:, :4], t[:, :4], z_loss=0.05)  # the same 4 positions alone
    assert torch.allclose(a, b, atol=1e-6)


def test_without_masked_targets_it_is_the_plain_mean_cross_entropy():
    torch.manual_seed(2)
    logits, t = torch.randn(3, 7, 15), torch.randint(0, 15, (3, 7))
    ref = F.cross_entropy(logits.reshape(-1, 15), t.reshape(-1))
    ref = ref + 0.01 * torch.logsumexp(logits.reshape(-1, 15), dim=-1).pow(2).mean()
    assert torch.allclose(masked_cross_entropy(logits, t, z_loss=0.01), ref, atol=1e-6)


@pytest.mark.parametrize("chunk", [1, 5, 13, 1000])
@pytest.mark.parametrize("z_loss", [0.0, 1e-2])
def test_chunked_loss_with_masked_targets_matches_the_plain_one(chunk, z_loss):
    torch.manual_seed(3)
    h = torch.randn(2, 11, 16, requires_grad=True)
    w = torch.randn(30, 16, requires_grad=True)
    t = torch.randint(0, 30, (2, 11))
    t[torch.rand(2, 11) < 0.6] = IGNORE_INDEX
    t[0, 0] = 4  # at least one real target
    ref = masked_cross_entropy((h @ w.T).float(), t, z_loss)
    g_ref = torch.autograd.grad(ref, (h, w))
    out = chunked_cross_entropy(h, w, t, chunk, z_loss)
    g = torch.autograd.grad(out, (h, w))
    assert torch.allclose(out, ref, atol=2e-6)
    assert all(torch.allclose(a, b, atol=2e-6) for a, b in zip(g, g_ref, strict=True))


def test_model_loss_ignores_masked_targets_in_both_loss_paths():
    plain, chunked = make_model(z_loss=1e-2), make_model(z_loss=1e-2, ce_chunk_tokens=7)
    chunked.load_state_dict(plain.state_dict())
    plain.train()
    chunked.train()
    ids = torch.randint(0, 512, (2, 20))
    t = torch.randint(0, 512, (2, 20))
    t[:, :12] = IGNORE_INDEX
    _, a = plain(ids, t)
    _, b = chunked(ids, t)
    assert torch.allclose(a, b, atol=1e-5)
    logits, _ = plain(ids)
    keep = t != IGNORE_INDEX
    ce = F.cross_entropy(logits.float()[keep], t[keep])
    z = torch.logsumexp(logits.float()[keep], dim=-1).pow(2).mean()
    assert torch.allclose(a, ce + 1e-2 * z, atol=1e-5)


# ------------------------------------------------------------------ segment layout
def test_segment_positions_restart_in_every_segment():
    seg = torch.tensor([SEG, [1, 2, 2, 2, 2, 2, 2, 2]])
    assert segment_positions(seg).tolist() == [[0, 1, 2, 0, 1, 0, 0, 1], [0, 0, 1, 2, 3, 4, 5, 6]]


def test_segment_mask_is_causal_block_diagonal_and_never_empty():
    mask = segment_causal_mask(torch.tensor([SEG]))
    assert mask.shape == (1, 1, 8, 8)
    m = mask[0, 0].int()
    assert m.tolist() == [
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0],
        [0, 0, 0, 1, 1, 0, 0, 0],
        [0, 0, 0, 0, 0, 1, 0, 0],
        [0, 0, 0, 0, 0, 0, 1, 0],
        [0, 0, 0, 0, 0, 0, 1, 1],
    ]
    assert mask[0, 0].diagonal().all()  # every token can at least see itself


def test_rope_with_explicit_positions_matches_the_contiguous_slice():
    rope = RotaryEmbedding(16, 64)
    x = torch.randn(2, 3, 10, 16)
    pos = torch.arange(10).expand(2, 10)
    assert torch.allclose(rope(x, positions=pos), rope(x), atol=1e-6)
    assert torch.allclose(rope(x, positions=pos + 5), rope(x, start_pos=5), atol=1e-6)
    # a different offset per row, and a restart in the middle of a row
    mixed = torch.stack([torch.arange(10), torch.cat([torch.arange(4), torch.arange(6)])])
    out = rope(x, positions=mixed)
    assert torch.allclose(out[0], rope(x[:1])[0], atol=1e-6)
    assert torch.allclose(out[1, :, 4:], rope(x[1:, :, 4:])[0], atol=1e-6)


# ------------------------------------------------------------------ packed == separate
def _three_sequences(vocab: int):
    g = torch.Generator().manual_seed(7)
    return [torch.randint(0, vocab, (n,), generator=g) for n in (9, 5, 12)]


def _pack(seqs, width):
    row = torch.zeros(1, width, dtype=torch.long)
    seg = torch.zeros(1, width, dtype=torch.long)
    at, spans = 0, []
    for k, s in enumerate(seqs, start=1):
        row[0, at : at + len(s)] = s
        seg[0, at : at + len(s)] = k
        spans.append((at, at + len(s)))
        at += len(s)
    return row, seg, spans  # the rest of the row stays segment 0: padding


@pytest.mark.parametrize("impl", ["manual", "sdpa"])
def test_packed_row_gives_every_conversation_its_standalone_logits(impl):
    model = make_model(attn_impl=impl)
    seqs = _three_sequences(model.cfg.vocab_size)
    row, seg, spans = _pack(seqs, width=32)
    with torch.no_grad():
        packed, _ = model(row, segment_ids=seg)
        leaky, _ = model(row)  # the same row WITHOUT isolation
        for s, (a, b) in zip(seqs, spans, strict=True):
            alone, _ = model(s[None])
            assert torch.allclose(packed[0, a:b], alone[0], atol=1e-4), (impl, a, b)
        # the test has teeth: without segment_ids, everything after the first conversation changes
        a, b = spans[1]
        assert not torch.allclose(leaky[0, a:b], model(seqs[1][None])[0][0], atol=1e-3)
    assert torch.isfinite(packed).all()  # padding slots stay finite as well


def test_packed_loss_is_the_token_weighted_mean_of_the_separate_losses():
    model = make_model(attn_impl="manual", z_loss=0.0)
    seqs = _three_sequences(model.cfg.vocab_size)
    row, seg, spans = _pack(seqs, width=32)
    # next-token targets inside each conversation; the last token of one never predicts the next
    y = torch.full_like(row, IGNORE_INDEX)
    for a, b in spans:
        y[0, a : b - 1] = row[0, a + 1 : b]
    with torch.no_grad():
        _, packed = model(row, y, segment_ids=seg)
        total, count = 0.0, 0
        for s in seqs:
            _, loss = model(s[None, :-1], s[None, 1:])
            total += loss.item() * (len(s) - 1)
            count += len(s) - 1
    assert torch.allclose(packed, torch.tensor(total / count), atol=1e-5)


def test_packed_gradients_match_the_separate_ones():
    packed_m = make_model(attn_impl="sdpa", z_loss=0.0)
    alone_m = make_model(attn_impl="sdpa", z_loss=0.0)
    seqs = _three_sequences(packed_m.cfg.vocab_size)
    row, seg, spans = _pack(seqs, width=32)
    y = torch.full_like(row, IGNORE_INDEX)
    for a, b in spans:
        y[0, a : b - 1] = row[0, a + 1 : b]
    _, loss = packed_m(row, y, segment_ids=seg)
    loss.backward()
    count = sum(len(s) - 1 for s in seqs)
    for s in seqs:  # sum of (n_i / N) * mean loss_i  ==  the packed mean
        _, li = alone_m(s[None, :-1], s[None, 1:])
        (li * (len(s) - 1) / count).backward()
    for (name, p), q in zip(packed_m.named_parameters(), alone_m.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad, atol=1e-5), name


def test_segment_ids_and_a_kv_cache_do_not_mix():
    model = make_model()
    ids = torch.randint(0, 512, (1, 8))
    with pytest.raises(ValueError, match="KV cache"):
        model(ids, cache=model.new_cache(1), segment_ids=torch.ones_like(ids))


def test_packed_forward_works_with_activation_checkpointing():
    plain = make_model(attn_impl="manual")
    ckpt = make_model(attn_impl="manual", checkpoint_blocks=True)
    ckpt.load_state_dict(plain.state_dict())
    plain.train()
    ckpt.train()
    seqs = _three_sequences(512)
    row, seg, spans = _pack(seqs, width=32)
    y = torch.full_like(row, IGNORE_INDEX)
    for a, b in spans:
        y[0, a : b - 1] = row[0, a + 1 : b]
    _, l1 = plain(row, y, segment_ids=seg)
    _, l2 = ckpt(row, y, segment_ids=seg)
    l1.backward()
    l2.backward()
    assert torch.allclose(l1, l2, atol=1e-6)
    for p, q in zip(plain.parameters(), ckpt.parameters(), strict=True):
        assert torch.allclose(p.grad, q.grad, atol=1e-5)
