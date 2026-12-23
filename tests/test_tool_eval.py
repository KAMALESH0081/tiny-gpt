"""The tool-use evaluation (Phase 9): its scoring rules, and the shortcut it is built on."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from tinygpt.config import load_config  # noqa: E402
from tinygpt.eval.tool_eval import (  # noqa: E402
    build_cases,
    evaluate_tools,
    exact_turns,
    format_report,
    load_dialogues,
    score,
    write_turn,
)
from tinygpt.model import GPT  # noqa: E402
from tinygpt.optim.adamw import AdamW  # noqa: E402
from tinygpt.posttrain.chat import ChatFormat  # noqa: E402
from tinygpt.posttrain.synth import generate  # noqa: E402
from tinygpt.tokenizer import BPETokenizer  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
DEVICE = torch.device("cpu")


@pytest.fixture(scope="module")
def world():
    """A small byte-level tokenizer, three dialogues (two with a tool call) plus a fourth the model
    never trains on, and a tiny model trained until it has memorised the first three."""
    pool = generate(80, seed=7)
    one = [d for d in pool if len(d.meta["kinds"]) == 1]
    calls = [d for d in one if any(m.is_call for m in d.messages)]
    plain = [d for d in one if not any(m.is_call for m in d.messages)]
    seen, unseen = [calls[0], calls[1], plain[0]], calls[2]
    tok = BPETokenizer.train([m.content for d in pool for m in d.messages], vocab_size=400)
    fmt = ChatFormat(tok)
    cfg = replace(
        load_config(CONFIGS / "debug_cpu.yaml").model,
        vocab_size=400,
        seq_len=1024,
        d_model=48,
    )
    torch.manual_seed(0)
    model = GPT(cfg)
    rendered = [fmt.render(d.messages) for d in seen]
    width = max(len(r.ids) for r in rendered)
    x = torch.full((3, width), tok.pad_id)
    y = torch.full((3, width), -100)
    for row, r in enumerate(rendered):
        x[row, : len(r.ids)] = torch.tensor(r.ids)
        for j in range(1, len(r.ids)):
            if r.mask[j]:
                y[row, j - 1] = r.ids[j]
    opt = AdamW(model.parameters(), lr=4e-3, weight_decay=0.0)
    model.train()
    for _ in range(200):
        opt.zero_grad()
        model(x, y)[1].backward()
        opt.step()
    model.eval()
    return model, fmt, seen, unseen


# ------------------------------------------------------------------ the scoring rules
def written(fmt, text, call=True, end=True):
    ids = fmt.tok.encode(text, allow_special=False)
    return [*([fmt.tool_call] if call else []), *ids, *([fmt.end] if end else [])]


def test_a_call_is_scored_by_what_it_is_and_what_it_returns(world):
    _, fmt, seen, _ = world
    d = seen[0]
    _, cases = build_cases(fmt, [d])
    case = cases[0]
    assert case.kind == "call"
    gold = case.call
    assert all(score(fmt, case, case.gold).values())  # the gold turn passes everything

    # the same call with different JSON spacing: the same tool, arguments and result, yet not
    # token-for-token the gold turn
    sloppy = json.dumps({"name": gold.name, "arguments": gold.arguments}, separators=(",", ":"))
    s = score(fmt, case, written(fmt, sloppy))
    assert s["valid"] and s["name"] and s["args"] and s["result"] and not s["exact"]

    # a wrong argument: well formed and the right tool, but not the same call
    other = {"name": "calculator", "arguments": {"expression": "1 + 1"}}
    s = score(fmt, case, written(fmt, json.dumps(other)))
    assert s["valid"] and not s["args"] and not s["result"]

    unknown = json.dumps({"name": "oracle", "arguments": {}})
    s = score(fmt, case, written(fmt, unknown))
    assert s["decision"] and not s["valid"] and not s["name"] and not s["result"]

    s = score(fmt, case, written(fmt, '{"name": "calc', end=False))  # ran out before <|end|>
    assert s["decision"] and not s["valid"]

    s = score(fmt, case, written(fmt, "It is 4.", call=False))  # answered without the tool
    assert not s["decision"] and not s["valid"]


def test_an_answer_must_report_the_result_and_a_plain_reply_must_not_call(world):
    _, fmt, seen, _ = world
    _, cases = build_cases(fmt, [seen[0], seen[2]])
    answer = next(c for c in cases if c.kind == "answer")
    reply = next(c for c in cases if c.kind == "reply")

    assert score(fmt, answer, answer.gold)["reports"]
    s = score(fmt, answer, written(fmt, "That is a big number.", call=False))
    assert s["decision"] and not s["reports"]
    s = score(fmt, answer, written(fmt, f"{answer.result} " + "x" * 5, call=False, end=False))
    assert not s["reports"]  # never finished
    s = score(fmt, answer, written(fmt, '{"name": "date", "arguments": {"op": "today"}}'))
    assert not s["decision"] and not s["reports"]

    assert score(fmt, reply, reply.gold)["decision"]
    s = score(fmt, reply, written(fmt, '{"name": "date", "arguments": {"op": "today"}}'))
    assert not s["decision"]


def test_frozen_sets_round_trip_through_jsonl(world, tmp_path):
    _, _, seen, _ = world
    path = tmp_path / "eval.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for d in seen:
            msgs = [
                {"role": m.role, "content": m.content, "is_call": m.is_call} for m in d.messages
            ]
            f.write(json.dumps({"messages": msgs, "meta": d.meta}, ensure_ascii=False) + "\n")
    back = load_dialogues(path)
    assert [d.messages for d in back] == [d.messages for d in seen]
    assert [d.meta for d in back] == [d.meta for d in seen]


# ------------------------------------------------------------------ the shortcut
def test_one_forward_pass_finds_exactly_the_turns_that_greedy_decoding_gets_right(world):
    """The claim behind ``exact_turns``: with the gold prefix, greedy decoding writes the gold turn
    iff the argmax at every position of the turn is the gold token. Compared here with real
    generation, on dialogues the model has memorised and one it has not."""
    model, fmt, seen, unseen = world
    dialogues = [*seen, unseen]
    rendered, cases = build_cases(fmt, dialogues)
    flags = [
        f
        for per_dialogue in exact_turns(model, rendered, DEVICE, batch_size=3)
        for f in per_dialogue
    ]
    generated = [write_turn(model, fmt, c, DEVICE, slack=40) == c.gold for c in cases]
    assert flags == generated
    assert any(flags) and not all(flags)  # not a vacuous comparison


def test_the_report_counts_every_turn_and_ranks_the_memorised_dialogues_first(world):
    model, fmt, seen, unseen = world
    rep = evaluate_tools(model, fmt, [*seen, unseen], DEVICE)
    assert rep["dialogues"] == 4 and rep["turns"] == sum(
        rep[k]["n"] for k in ("call", "answer", "reply")
    )
    assert (
        0.5 <= rep["dialogue_exact"] < 1.0
    )  # the three seen dialogues are reproduced, the fourth not
    assert rep["call"]["decision"] >= rep["call"]["args"]
    assert sum(t["n"] for t in rep["by_tool"].values()) == rep["call"]["n"]
    assert "dialogues" in format_report("tiny", rep)
