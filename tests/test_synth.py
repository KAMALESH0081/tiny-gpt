"""The synthetic tool-use dialogues and the fact base behind them (Phase 9)."""

from __future__ import annotations

import pytest

from tinygpt.agent import facts as facts_module
from tinygpt.agent.facts import REAL_FACTS
from tinygpt.agent.tools import NO_RESULTS, KnowledgeBase, check_call, parse_call
from tinygpt.posttrain import synth
from tinygpt.posttrain.chat import SYSTEM_PROMPT, check_messages
from tinygpt.posttrain.synth import KINDS, generate, number_words, verify


@pytest.fixture(scope="module")
def train():
    return generate(1500, seed=21)


@pytest.fixture(scope="module")
def held():
    return generate(600, seed=22, heldout=True)


# ------------------------------------------------------------------ the fact base
def test_every_real_fact_is_found_by_its_own_query_and_by_nothing_else():
    kb = KnowledgeBase([f.sentence for f in REAL_FACTS])
    assert len({f.sentence for f in REAL_FACTS}) == len(REAL_FACTS) > 150
    for f in REAL_FACTS:
        assert kb.search(f.query, limit=5) == f.sentence, f.query
    assert len(facts_module.CAPITALS) > 60  # enough for capital follow-ups in both splits


def test_the_fact_split_has_enough_on_both_sides():
    held = [f for f in REAL_FACTS if synth.is_held(f.sentence)]
    assert 0.15 < len(held) / len(REAL_FACTS) < 0.3
    assert sum(f.query.startswith("capital of ") for f in held) >= 8


# ------------------------------------------------------------------ helpers
def test_number_words():
    assert [number_words(n) for n in (0, 7, 17, 20, 23, 40, 99)] == [
        "zero", "seven", "seventeen", "twenty", "twenty-three", "forty", "ninety-nine",
    ]  # fmt: skip


# ------------------------------------------------------------------ dialogues
def test_generation_is_reproducible_and_seed_dependent():
    a, b, c = generate(40, seed=5), generate(40, seed=5), generate(40, seed=6)
    assert [(d.messages, d.meta) for d in a] == [(d.messages, d.meta) for d in b]
    assert [d.messages for d in a] != [d.messages for d in c]


def test_every_tool_result_is_what_the_real_tools_return(train, held):
    assert all(verify(d) for d in train + held)


def test_structure_is_well_formed(train, held):
    for d in train + held:
        check_messages(d.messages)
        assert d.messages[0].role == "system" and d.messages[0].content == SYSTEM_PROMPT
        assert d.messages[1].role == "user" and d.messages[-1].role == "assistant"
        assert sum(m.role == "user" for m in d.messages) == len(d.meta["kinds"]) <= 4
        for m in d.messages:
            if m.is_call:  # every call is exactly what the tools accept
                call = parse_call(m.content)
                assert call is not None and check_call(call) is None, m.content


def test_a_final_answer_repeats_the_tool_result_it_is_based_on(train, held):
    for d in train + held:
        for i, m in enumerate(d.messages[:-1]):
            nxt = d.messages[i + 1]
            if m.role == "tool" and nxt.role == "assistant" and not nxt.is_call:
                if m.content.startswith("error:"):
                    assert nxt.content.startswith("Sorry"), (m.content, nxt.content)
                elif m.content == NO_RESULTS:
                    assert nxt.content in synth.MISSING_ANSWERS
                else:
                    assert m.content in nxt.content, (m.content, nxt.content)


def test_all_kinds_all_tools_and_multi_step_exchanges_occur(train):
    kinds = {k for d in train for k in d.meta["kinds"]}
    assert kinds == {k for k, _ in KINDS}
    tools = {parse_call(m.content).name for d in train for m in d.messages if m.is_call}
    assert tools == {"calculator", "convert", "date", "search"}
    assert {len(d.meta["kinds"]) for d in train} == {1, 2, 3, 4}

    def back_to_back_calls(d):
        m = d.messages
        return any(m[i].is_call and m[i + 2].is_call for i in range(len(m) - 2))

    two_calls = [d for d in train if back_to_back_calls(d)]
    assert len(two_calls) > 20  # "how many days until Christmas": date today, then days_between


def test_follow_ups_use_the_previous_result(train):
    def calls(d):
        return [(m.content, parse_call(m.content)) for m in d.messages if m.is_call]

    chained = 0
    for d in train:
        results = [m.content for m in d.messages if m.role == "tool"]
        exprs = [c.arguments["expression"] for _, c in calls(d) if c.name == "calculator"]
        chained += any(
            len(x) > 1 and x.split()[0] in results and x.split()[0] != x for x in exprs[1:]
        )
    assert chained > 30  # "now multiply that by 3"  ->  expression "391 * 3"


def test_unsupported_requests_and_small_talk_never_call_a_tool(train):
    no_tool = [d for d in train if set(d.meta["kinds"]) <= {"chat", "unsupported"}]
    assert len(no_tool) > 50
    assert all(not any(m.is_call for m in d.messages) for d in no_tool)


# ------------------------------------------------------------------ held-out really is held out
def test_phrasing_lists_do_not_overlap_between_train_and_heldout():
    lists = vars(synth)
    pairs = [(n, n.replace("_TRAIN", "_HELD")) for n in lists if n.endswith("_TRAIN")]
    assert len(pairs) >= 15
    for train_name, held_name in pairs:
        tr, he = lists[train_name], lists[held_name]
        norm = lambda x: {str(v) for v in (x.items() if isinstance(x, dict) else x)}  # noqa: E731
        assert norm(tr) and norm(he), (train_name, held_name)
        assert not norm(tr) & norm(he), (train_name, held_name)


def test_heldout_facts_and_names_never_appear_in_training_conversations(train, held):
    seen_train = {s for d in train for s in d.meta["kb"]}
    seen_held = {s for d in held for s in d.meta["kb"]}
    assert seen_train and seen_held
    assert not seen_train & seen_held
    assert all(d.meta["heldout"] for d in held) and not any(d.meta["heldout"] for d in train)
    real = {f.sentence for f in REAL_FACTS}  # the rest are invented entities
    fictional_held = {s for s in seen_held if s not in real}
    fictional_train = {s for s in seen_train if s not in real}
    assert len(fictional_held) > 100 and len(fictional_train) > 300  # plenty of distinct names


def test_the_search_results_in_a_dialogue_come_from_its_own_kb(held):
    d = next(d for d in held if "search" in d.meta["kinds"])
    sentences = [m.content for m in d.messages if m.role == "tool"]
    assert any(s in d.meta["kb"] for s in sentences)
