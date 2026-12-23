"""The agent loop and the UI's conversation format (Phase 9, for the web demo): events, tool
round trip, round limit, context fitting. The model is scripted: the loop does not care who writes
the ids, so these tests need no training."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from tinygpt.agent.loop import Agent, PromptTooLong
from tinygpt.agent.tools import KnowledgeBase
from tinygpt.agent.wire import messages_from_turns
from tinygpt.posttrain.chat import ChatFormat, Message
from tinygpt.tokenizer import BPETokenizer

CORPUS = ["the cat sat on the mat. what is 17 times 23? the answer is 391. calculator"] * 40


@pytest.fixture(scope="module")
def fmt() -> ChatFormat:
    return ChatFormat(BPETokenizer.train(CORPUS, vocab_size=300))


class Scripted(Agent):
    """An agent whose 'model' writes the next prepared turn; it remembers what it was shown."""

    def __init__(self, fmt, turns, seq_len=2000, **kw):
        stub = SimpleNamespace(cfg=SimpleNamespace(seq_len=seq_len), eval=lambda: stub)
        super().__init__(stub, fmt, kb=KnowledgeBase(["The sky is blue."]), **kw)
        self.turns, self.seen = list(turns), []

    def _tokens(self, messages):
        self.seen.append(list(messages))
        yield from self.turns.pop(0)


def call_turn(fmt, name, args):
    body = fmt.tok.encode(json.dumps({"name": name, "arguments": args}), allow_special=False)
    return [fmt.tool_call, *body, fmt.end]


def text_turn(fmt, text):
    return [*fmt.tok.encode(text, allow_special=False), fmt.end]


def test_a_call_runs_the_real_tool_and_the_model_answers_with_the_result(fmt):
    agent = Scripted(
        fmt,
        [call_turn(fmt, "calculator", {"expression": "17 * 23"}), text_turn(fmt, "It is 391.")],
    )
    events = list(agent.run([Message.user("what is 17 times 23?")]))
    kinds = [e["type"] for e in events]
    assert kinds[:2] == ["tool_call", "tool_result"] and set(kinds[2:]) == {"text"}
    assert events[0]["name"] == "calculator" and events[0]["args"] == {"expression": "17 * 23"}
    assert events[1] == {"type": "tool_result", "id": events[0]["id"], "result": "391"}
    assert "".join(e["delta"] for e in events[2:]) == "It is 391."
    # the second turn was written after seeing system, user, the call and its result
    assert [m.role for m in agent.seen[1]] == ["system", "user", "assistant", "tool"]
    assert agent.seen[1][2].is_call and agent.seen[1][3].content == "391"


def test_an_answer_streams_as_deltas_that_add_up(fmt):
    agent = Scripted(fmt, [text_turn(fmt, "the cat sat on the mat.")])
    events = list(agent.run([Message.user("hi")]))
    assert {e["type"] for e in events} == {"text"} and len(events) > 1
    assert "".join(e["delta"] for e in events) == "the cat sat on the mat."


def test_a_call_with_wrong_arguments_still_runs_and_the_tool_reports_the_error(fmt):
    agent = Scripted(fmt, [call_turn(fmt, "calculator", {"expr": "1"}), text_turn(fmt, "Sorry.")])
    events = list(agent.run([Message.user("1?")]))
    assert events[1]["result"].startswith("error:")
    assert agent.seen[1][-1].content.startswith("error:")


def test_a_broken_call_becomes_a_visible_note_and_ends_the_turn(fmt):
    body = fmt.tok.encode('{"name": "calc', allow_special=False)
    agent = Scripted(fmt, [[fmt.tool_call, *body, fmt.end]])
    events = list(agent.run([Message.user("x")]))
    assert len(events) == 1 and "broken tool call" in events[0]["delta"]


def test_the_loop_stops_after_max_rounds_calls(fmt):
    calls = [call_turn(fmt, "calculator", {"expression": "1 + 1"}) for _ in range(10)]
    agent = Scripted(fmt, calls, max_rounds=4)
    events = list(agent.run([Message.user("again")]))
    assert [e["type"] for e in events].count("tool_call") == 4
    assert events[-1]["type"] == "text" and "stopped after 4" in events[-1]["delta"]


def test_old_exchanges_are_dropped_to_make_room_but_the_system_prompt_stays(fmt):
    agent = Scripted(fmt, [], seq_len=400, max_new_tokens=100)
    long = "the cat sat on the mat. " * 12
    history = [Message.system()]
    for _ in range(6):
        history += [Message.user(long), Message.assistant(long)]
    history.append(Message.user("and now?"))
    fitted = agent._fit(history)
    assert fitted[0].role == "system" and fitted[1].role == "user"
    assert fitted[-1].content == "and now?" and len(fitted) < len(history)
    assert len(fmt.prompt(fitted)) <= 300
    with pytest.raises(PromptTooLong):
        agent._fit([Message.system(), Message.user(long * 20)])


def test_the_ui_format_becomes_template_messages(fmt):
    calc = {"type": "tool_call", "id": "a", "name": "calculator", "args": {"expression": "2+2"}}
    cut_off = {"type": "tool_call", "id": "b", "name": "date", "args": {"op": "today"}}
    said = {"type": "text", "text": "It is 4."}
    turns = [
        {"role": "user", "content": [{"type": "text", "text": "2+2?"}]},
        {"role": "assistant", "content": [{**calc, "result": 4}, cut_off, said]},
        {"role": "user", "content": [{"type": "text", "text": "and times 3?"}]},
    ]
    ms = messages_from_turns(turns)
    roles = [(m.role, m.is_call) for m in ms]
    assert roles == [
        ("user", False),
        ("assistant", True),
        ("tool", False),
        ("assistant", False),
        ("user", False),
    ]
    assert ms[2].content == "4" and json.loads(ms[1].content)["name"] == "calculator"
    fmt.render([Message.system(), *ms])  # the template accepts it
    for bad in ([], [{"role": "assistant", "content": [{"type": "text", "text": "hi"}]}]):
        with pytest.raises(ValueError):
            messages_from_turns(bad)


def test_the_cached_decoding_loop_runs_a_real_model_and_stops_at_the_limit(fmt):
    from dataclasses import replace
    from pathlib import Path

    from tinygpt.config import load_config
    from tinygpt.model import GPT

    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "debug_cpu.yaml").model
    agent = Agent(GPT(replace(cfg, seq_len=512)), fmt, max_new_tokens=12)
    ids = list(agent._tokens([Message.system(), Message.user("hi")]))
    assert 1 <= len(ids) <= 12 and (len(ids) == 12 or ids[-1] == fmt.end)
    again = list(agent._tokens([Message.system(), Message.user("hi")]))
    assert again[0] == ids[0]  # the first token (a call or an answer) is greedy, so it never varies
