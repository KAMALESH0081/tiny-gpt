"""Whole-conversation agent evaluation (Phase 11): turn splitting and scoring, with stand-in agents
(the evaluation does not care who writes the turns, so no model is needed)."""

from __future__ import annotations

import random

from tinygpt.agent.tools import NO_RESULTS, run_tool
from tinygpt.eval.agent_eval import evaluate_agent, user_turns
from tinygpt.posttrain.chat import Message
from tinygpt.posttrain.rl_prompts import insert_stories
from tinygpt.posttrain.synth import MISSING_ANSWERS
from tinygpt.posttrain.synth import generate as generate_dialogues


class Oracle:
    """Plays the gold turns of the dialogue it is asked about, by looking the user message up."""

    def __init__(self, dialogues, spoil: bool = False):
        self.by_user = {}
        for d in dialogues:
            for t in user_turns(d):
                self.by_user[t["user"]] = (d, t)
        self.spoil = spoil

    def run(self, history, env):
        d, t = self.by_user[history[-1].content]
        for i, call in enumerate(t["calls"]):
            res = run_tool(call, env)
            yield {"type": "tool_call", "id": str(i), "name": call.name, "args": call.arguments}
            yield {"type": "tool_result", "id": str(i), "result": res}
        gold = [m for m in d.messages if m.role == "assistant" and not m.is_call]
        text = "zzz" if self.spoil else next(m.content for m in gold if m.content)
        if t["results"] and not self.spoil:
            res = t["results"][-1]  # "reports the result": a substring test, with two special cases
            text = "Sorry, that failed." if res.startswith("error:") else res
            text = sorted(MISSING_ANSWERS)[0] if res == NO_RESULTS else text
        yield {"type": "text", "delta": text}


def unique(ds):
    """Dialogues whose user messages occur nowhere else (the stand-in finds a turn by its text)."""
    texts = [t["user"] for d in ds for t in user_turns(d)]
    return [d for d in ds if all(texts.count(t["user"]) == 1 for t in user_turns(d))]


def test_user_turns_split_a_dialogue_and_mark_story_turns_unscored():
    d = generate_dialogues(1, seed=4)[0]
    turns = user_turns(d)
    assert sum(len(t["calls"]) for t in turns) == sum(m.is_call for m in d.messages)
    assert all(len(t["calls"]) == len(t["results"]) for t in turns)
    story = [Message.user("Tell me a story."), Message.assistant("Once upon a time. The end.")]
    mixed = insert_stories(d, [story], random.Random(0))
    flags = [t["scored"] for t in user_turns(mixed)]
    assert len(flags) == len(turns) + 1 and flags.count(False) == 1


def test_a_stand_in_that_plays_the_gold_calls_scores_100_and_a_spoiled_one_does_not():
    ds = unique(generate_dialogues(40, seed=3))
    assert len(ds) >= 8
    rep = evaluate_agent(Oracle(ds), ds)
    assert rep["conversation_success"] == 1.0 and rep["tool"]["n"] > 0
    spoiled = evaluate_agent(Oracle(ds, spoil=True), ds)
    assert spoiled["tool"]["success"] < 0.2 and spoiled["conversation_success"] < 0.3


def test_the_agents_own_history_is_what_the_next_turn_sees():
    ds = unique([d for d in generate_dialogues(30, seed=5) if len(user_turns(d)) > 1])[:1]
    seen = []

    class Spy(Oracle):
        def run(self, history, env):
            seen.append([m.role for m in history])
            yield from super().run(history, env)

    evaluate_agent(Spy(ds), ds)
    assert seen[0] == ["user"] and seen[1][:1] == ["user"] and len(seen[1]) > 2


def test_the_chat_cli_streams_and_keeps_the_agents_own_turn_in_the_history():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "chat_cli", Path(__file__).resolve().parents[1] / "scripts" / "chat.py"
    )
    chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chat)

    class Fake:
        def run(self, history, env=None):
            yield {
                "type": "tool_call",
                "id": "1",
                "name": "calculator",
                "args": {"expression": "1+1"},
            }
            yield {"type": "tool_result", "id": "1", "result": "2"}
            yield {"type": "text", "delta": "1+1 = "}
            yield {"type": "text", "delta": "2."}

    shown, history = [], []
    chat.converse(Fake(), history, "what is 1+1?", out=lambda *a, **k: shown.append(a[0]))
    assert "[result] 2" in shown and "2." in shown and "[tool] calculator" in shown[0]
    assert [m.role for m in history] == ["user", "assistant", "tool", "assistant"]
    assert history[1].is_call and history[3].content == "1+1 = 2."
