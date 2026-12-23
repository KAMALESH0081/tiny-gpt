"""Packing and the on-disk SFT dataset (Phase 9)."""

from __future__ import annotations

import json
import random

import numpy as np
import pytest

from tinygpt.model.loss import IGNORE_INDEX
from tinygpt.posttrain.chat import ChatFormat, Message, Rendered
from tinygpt.posttrain.packing import MAX_SEGMENTS, pack, pack_indices
from tinygpt.posttrain.sft_data import SFTData, valid_targets, write_split
from tinygpt.tokenizer import BPETokenizer

PAD = 7


# ------------------------------------------------------------------ pack_indices
def test_best_fit_decreasing_packs_a_perfectly_packable_set_perfectly():
    rows, dropped = pack_indices([6, 5, 4, 3, 2, 1], capacity=7)
    assert dropped == []
    assert sorted(i for r in rows for i in r) == [0, 1, 2, 3, 4, 5]
    assert len(rows) == 3  # (6+1), (5+2), (4+3): three full rows, nothing wasted
    assert sorted(sum([6, 5, 4, 3, 2, 1][i] for i in r) for r in rows) == [7, 7, 7]


def test_every_conversation_lands_in_exactly_one_row_within_capacity():
    rng = random.Random(0)
    lengths = [rng.randint(1, 60) for _ in range(400)]
    rows, dropped = pack_indices(lengths, capacity=100)
    assert dropped == []
    assert sorted(i for r in rows for i in r) == list(range(400))
    assert all(sum(lengths[i] for i in r) <= 100 for r in rows)
    assert sum(lengths) / (100 * len(rows)) > 0.97  # a handful of rows are not quite full


def test_too_long_and_empty_conversations_are_dropped_not_cut():
    rows, dropped = pack_indices([5, 12, 0, 3, 10], capacity=10)
    assert dropped == [1, 2]
    assert sorted(i for r in rows for i in r) == [0, 3, 4]


def test_packing_is_deterministic():
    lengths = [random.Random(3).randint(1, 40) for _ in range(5)] * 40
    assert pack_indices(lengths, 64) == pack_indices(lengths, 64)


def test_a_row_never_gets_more_segments_than_a_uint8_can_number():
    rows, dropped = pack_indices([1] * 700, capacity=1000)
    assert dropped == [] and sum(len(r) for r in rows) == 700
    assert max(len(r) for r in rows) <= MAX_SEGMENTS


# ------------------------------------------------------------------ pack
def conv(ids, mask):
    return Rendered(list(ids), list(mask))


def test_pack_arrays_hold_tokens_segment_ids_and_masks():
    a = conv([10, 11, 12, 13], [0, 0, 1, 1])
    b = conv([20, 21], [0, 1])
    c = conv([30] * 9, [1] * 9)  # too long for a row of 8
    p = pack([a, b, c], capacity=8, pad_id=PAD)
    assert p.dropped == [2] and p.n_conversations == 2
    assert p.tokens.dtype == np.uint16 and p.seg.dtype == np.uint8 and p.mask.dtype == np.uint8
    assert p.tokens.shape == (1, 8)
    assert p.tokens[0].tolist() == [10, 11, 12, 13, 20, 21, PAD, PAD]
    assert p.seg[0].tolist() == [1, 1, 1, 1, 2, 2, 0, 0]
    assert p.mask[0].tolist() == [0, 0, 1, 1, 0, 1, 0, 0]
    assert p.real_tokens == 6 and p.fill == pytest.approx(6 / 8)


def test_valid_targets_skip_boundaries_padding_and_masked_tokens():
    seg = np.array([[1, 1, 1, 1, 2, 2, 0, 0]])
    mask = np.array([[0, 0, 1, 1, 0, 1, 0, 0]])
    # target j+1 counts if mask[j+1] and seg[j+1] == seg[j]
    assert valid_targets(seg, mask)[0].tolist() == [0, 1, 1, 0, 1, 0, 0]


# ------------------------------------------------------------------ the dataset on disk
def make_dataset(tmp_path, n_rows=10, width=9, seed=0):
    """n_rows rows whose first token is the row number, so a batch shows which rows it holds."""
    rng = np.random.default_rng(seed)
    tokens = rng.integers(10, 100, (n_rows, width)).astype(np.uint16)
    tokens[:, 0] = np.arange(n_rows)
    seg = np.ones((n_rows, width), np.uint8)
    seg[:, 5:] = 2  # two conversations per row: tokens 0-4 and 5-8
    mask = np.zeros((n_rows, width), np.uint8)
    mask[:, [3, 4, 7, 8]] = 1
    np.save(tmp_path / "train.tokens.npy", tokens)
    np.save(tmp_path / "train.seg.npy", seg)
    np.save(tmp_path / "train.mask.npy", mask)
    (tmp_path / "meta.json").write_text(json.dumps({"vocab_size": 100}), encoding="utf-8")
    return SFTData(tmp_path, "train"), tokens


def test_batch_has_x_y_and_segments_with_ignored_targets(tmp_path):
    data, tokens = make_dataset(tmp_path)
    x, y, seg = data.get_batch(3, 8, seed=1, step=0)
    assert x.shape == y.shape == seg.shape == (3, 8)
    first_rows = x[:, 0].tolist()  # the row numbers, since token 0 of row r is r
    for i, r in enumerate(first_rows):
        assert x[i].tolist() == tokens[r, :-1].tolist()
        # targets are tokens 1..8; trained at 3, 4 (conversation 1) and 7, 8 (conversation 2);
        # target 5 (first token of conversation 2) is never trained, even though mask[5] = 0 anyway
        want = [IGNORE_INDEX if j not in (3, 4, 7, 8) else int(tokens[r, j]) for j in range(1, 9)]
        assert y[i].tolist() == want
        assert seg[i].tolist() == [1, 1, 1, 1, 1, 2, 2, 2]


def test_a_batch_is_a_pure_function_of_seed_and_step(tmp_path):
    data, _ = make_dataset(tmp_path)
    a = data.get_batch(4, 8, seed=5, step=3)
    fresh = SFTData(tmp_path, "train")  # a new object: nothing carried over from earlier calls
    b = fresh.get_batch(4, 8, seed=5, step=3)
    assert all((p == q).all() for p, q in zip(a, b, strict=True))
    c = fresh.get_batch(4, 8, seed=5, step=4)
    assert not (a[0] == c[0]).all()
    d = fresh.get_batch(4, 8, seed=6, step=3)
    assert not (a[0] == d[0]).all()


def test_every_row_is_seen_once_per_epoch_even_when_a_batch_straddles_two_epochs(tmp_path):
    data, _ = make_dataset(tmp_path, n_rows=10)
    seen = []
    for step in range(5):  # 5 batches of 4 = 20 rows = exactly two epochs of 10
        seen += data.get_batch(4, 8, seed=2, step=step)[0][:, 0].tolist()
    assert sorted(seen[:10]) == list(range(10))
    assert sorted(seen[10:]) == list(range(10))
    assert seen[:10] != seen[10:]  # a new shuffle every epoch
    # step 2 holds rows 8..11 of the stream: the end of epoch 0 and the start of epoch 1
    assert data.get_batch(4, 8, seed=2, step=2)[0][:, 0].tolist() == seen[8:12]


def test_wrong_seq_len_is_refused(tmp_path):
    data, _ = make_dataset(tmp_path)
    with pytest.raises(ValueError, match=r"model\.seq_len"):
        data.get_batch(2, 16, seed=0, step=0)
    with pytest.raises(ValueError, match=r"model\.seq_len"):
        next(data.eval_batches(2, 16))


def test_eval_batches_cover_every_row_in_order_and_pad_the_last_batch(tmp_path):
    data, _ = make_dataset(tmp_path, n_rows=10)
    batches = list(data.eval_batches(4, 8))
    assert [b[0].shape[0] for b in batches] == [4, 4, 4]  # constant shape: 4, 4 and 2 + 2 padding
    firsts = [r for x, _, _ in batches for r in x[:, 0].tolist()]
    assert firsts[:10] == list(range(10))
    _, y, seg = batches[-1]
    assert (y[2:] == IGNORE_INDEX).all() and (seg[2:] == 0).all()  # the two padding rows
    assert sum(int((y != IGNORE_INDEX).sum()) for _, y, _ in batches) == 10 * 4
    assert len(list(data.eval_batches(4, 8, max_batches=2))) == 2


# ------------------------------------------------------------------ end to end, real template
@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(["the cat sat on the mat. it is 391 and 17 times 23."] * 30, 300)


def test_trained_targets_decode_to_exactly_the_assistant_text(tok, tmp_path):
    fmt = ChatFormat(tok)
    chats = [
        [Message.system("S"), Message.user("hi"), Message.assistant("yo")],
        [Message.user("2+2?"), Message.call("calculator", {"expression": "2+2"}),
         Message.result("4"), Message.assistant("It is 4.")],
        [Message.user("bye"), Message.assistant("ok")],
    ]  # fmt: skip
    packed = pack([fmt.render(c) for c in chats], capacity=200, pad_id=tok.pad_id)
    assert packed.tokens.shape[0] == 1 and packed.n_conversations == 3 and packed.fill < 1
    stats = write_split(tmp_path, "train", packed, tok)
    (tmp_path / "meta.json").write_text(
        json.dumps({"vocab_size": tok.vocab_size}), encoding="utf-8"
    )

    data = SFTData(tmp_path, "train")
    x, y, seg = data.get_batch(1, 199, seed=0, step=0)
    assert x.shape == (1, 199)
    trained = y[0][y[0] != IGNORE_INDEX].tolist()
    # packing order is longest first: the tool conversation, the greeting, the goodbye
    assert tok.decode(trained) == (
        '<|tool_call|>{"name": "calculator", "arguments": {"expression": "2+2"}}<|end|>'
        "It is 4.<|end|>"
        "yo<|end|>"
        "ok<|end|>"
    )
    assert stats["tokens"] == len(trained) and stats["conversations"] == 3 and stats["dropped"] == 0
    # bytes per trained token: the decoded bytes of those targets over their count
    assert stats["bytes_per_token"] == pytest.approx(len(tok.decode_bytes(trained)) / len(trained))
    assert seg.max() == 3 and seg[0, -1] == 0  # three conversations, then padding
