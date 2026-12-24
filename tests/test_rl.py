"""DPO, GRPO and their parts (Phase 10): the maths, and that each one learns on a toy problem."""

from __future__ import annotations

import math
import random
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

from tinygpt.agent.tools import call_text  # noqa: E402
from tinygpt.config import load_config  # noqa: E402
from tinygpt.eval.tool_eval import build_cases, scored_turns  # noqa: E402
from tinygpt.inference import generate  # noqa: E402
from tinygpt.model import GPT  # noqa: E402
from tinygpt.optim import AdamW  # noqa: E402
from tinygpt.posttrain.chat import ChatFormat, Message  # noqa: E402
from tinygpt.posttrain.rewards import turn_reward  # noqa: E402
from tinygpt.posttrain.rl import (  # noqa: E402
    completion_logprobs,
    dpo_loss,
    group_advantages,
    grpo_loss,
)
from tinygpt.posttrain.rl_prompts import insert_stories, mixed_cases  # noqa: E402
from tinygpt.posttrain.synth import generate as generate_dialogues  # noqa: E402
from tinygpt.tokenizer import BPETokenizer  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CORPUS = ["the cat sat on the mat. what is 17 times 23? the answer is 391. calculator"] * 40


def tiny_model(seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    cfg = replace(load_config(CONFIGS / "debug_cpu.yaml").model, seq_len=64)
    return GPT(cfg).eval()


@pytest.fixture(scope="module")
def fmt() -> ChatFormat:
    return ChatFormat(BPETokenizer.train(CORPUS, vocab_size=300))


# ------------------------------------------------------------------ the parts
def test_logits_from_is_a_slice_of_the_full_logits():
    m, x = tiny_model(), torch.randint(0, 512, (2, 12))
    full, _ = m(x)
    part, _ = m(x, logits_from=7)
    assert part.shape == (2, 5, 512) and torch.allclose(part, full[:, 7:], atol=1e-5)


def test_completion_logprobs_match_a_by_hand_computation_and_ignore_padding():
    m = tiny_model()
    prefix, a, b = [5, 6, 7, 8], [9, 10, 11], [12]
    logp, mask = completion_logprobs(m, prefix, [a, b])
    assert mask.tolist() == [[1, 1, 1], [1, 0, 0]]
    for row, comp in enumerate((a, b)):
        ids = torch.tensor([prefix + comp])
        ref = F.log_softmax(m(ids)[0][0].float(), -1)
        want = [ref[len(prefix) - 1 + j, t].item() for j, t in enumerate(comp)]
        assert logp[row, : len(comp)].tolist() == pytest.approx(want, abs=1e-5)


def test_dpo_loss_is_log2_when_policy_equals_reference_and_pushes_the_right_way():
    z = torch.zeros(3)
    loss, st = dpo_loss(z, z, z, z, beta=0.1)
    assert loss.item() == pytest.approx(math.log(2)) and st["acc"] == 0.0
    chosen = torch.tensor([-5.0], requires_grad=True)
    rejected = torch.tensor([-5.0], requires_grad=True)
    loss, _ = dpo_loss(chosen, rejected, torch.tensor([-5.0]), torch.tensor([-5.0]))
    loss.backward()
    assert chosen.grad.item() < 0 < rejected.grad.item()  # descent raises chosen, lowers rejected
    # worked value: margin = 0.1 * ((-4 - -5) - (-7 - -6)) = 0.2
    loss, st = dpo_loss(
        torch.tensor([-4.0]), torch.tensor([-7.0]), torch.tensor([-5.0]), torch.tensor([-6.0])
    )
    assert st["margin"] == pytest.approx(0.2) and loss.item() == pytest.approx(
        -math.log(1 / (1 + math.exp(-0.2)))
    )


def test_group_advantages_are_standardised_and_zero_for_a_group_that_agrees():
    a = group_advantages(torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0]))
    assert a.mean().abs() < 1e-6 and a.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)
    assert a[1] > 0 > a[0]
    assert group_advantages(torch.tensor([0.4, 0.4, 0.4])).abs().sum() == 0


def test_grpo_loss_kl_is_zero_at_the_reference_positive_away_and_the_sign_of_the_push():
    logp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    mask, adv = torch.ones(1, 2), torch.tensor([1.0])
    total, n, kl = grpo_loss(logp, logp.detach(), mask, adv, beta=0.5)
    assert kl == pytest.approx(0.0, abs=1e-7) and n.item() == 2
    total.backward()
    assert (logp.grad < 0).all()  # a positive advantage: descent raises the log-probability
    _, _, kl_away = grpo_loss(torch.tensor([[-1.0]]), torch.tensor([[-2.0]]), torch.ones(1, 1), adv)
    assert kl_away > 0
    total, n, _ = grpo_loss(logp, logp.detach(), torch.tensor([[1.0, 0.0]]), adv)
    assert n.item() == 1  # a padded position counts for nothing


# ------------------------------------------------------------------ they learn
PREFIX = [5, 6, 7, 8]
GOOD = set(range(100, 200))  # the "right" first token: any of a hundred ids (about 20% likely)


def prob_good(m: GPT) -> float:
    p = F.softmax(m(torch.tensor([PREFIX]))[0][0, -1], -1)
    return p[list(GOOD)].sum().item()


def test_grpo_raises_the_probability_of_rewarded_answers_on_a_toy_reward():
    m = tiny_model(1)
    ref = tiny_model(1)
    opt = AdamW(m.parameters(), lr=3e-3, weight_decay=0.0)
    before = prob_good(m)
    for step in range(40):
        torch.manual_seed(step)
        out = generate(m, torch.tensor([PREFIX]).repeat(16, 1), 2, temperature=1.0)
        samples = out[:, len(PREFIX) :].tolist()
        rewards = torch.tensor([float(s[0] in GOOD) for s in samples])
        adv = group_advantages(rewards)
        if adv.abs().sum() == 0:
            continue
        logp, mask = completion_logprobs(m, PREFIX, samples, grad=True)
        ref_logp, _ = completion_logprobs(ref, PREFIX, samples)
        total, n, _ = grpo_loss(logp, ref_logp, mask, adv, beta=0.0)
        opt.zero_grad()
        (total / n).backward()
        opt.step()
    assert prob_good(m.eval()) > before + 0.1


def test_dpo_raises_the_chosen_answer_relative_to_the_rejected_one():
    m, ref = tiny_model(2), tiny_model(2)
    opt = AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    chosen, rejected = [101, 102], [201, 202]
    with torch.no_grad():
        rc, rr = (completion_logprobs(ref, PREFIX, [c])[0].sum() for c in (chosen, rejected))
    for _ in range(30):
        pc = completion_logprobs(m, PREFIX, [chosen], grad=True)[0].sum()
        pr = completion_logprobs(m, PREFIX, [rejected], grad=True)[0].sum()
        loss, st = dpo_loss(pc[None], pr[None], rc[None], rr[None], beta=0.1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert st["acc"] == 1.0 and st["margin"] > 0.1


# ------------------------------------------------------------------ rewards and prompts
def test_every_gold_turn_earns_full_reward_and_the_partial_credits_add_up(fmt):
    cases = build_cases(fmt, generate_dialogues(30, seed=3))[1]
    assert {c.kind for c in cases} == {"call", "answer", "reply"}
    assert all(turn_reward(fmt, c, c.gold) == 1.0 for c in cases)
    call = next(c for c in cases if c.kind == "call" and c.call.name == "calculator")
    enc = lambda text: [fmt.tool_call, *fmt.tok.encode(text, allow_special=False), fmt.end]  # noqa: E731
    wrong = enc(call_text("calculator", {"expression": call.call.arguments["expression"] + " + 1"}))
    assert turn_reward(fmt, call, wrong) == pytest.approx(
        0.4
    )  # valid and the right tool, wrong value
    assert turn_reward(fmt, call, enc(call_text("search", {"query": "x"}))) == pytest.approx(0.2)
    assert turn_reward(fmt, call, enc('{"name": "calc')) == 0.0  # not JSON
    assert turn_reward(fmt, call, call.gold[:-1]) == 0.0  # never writes <|end|>
    plain = [*fmt.tok.encode("The answer is 391.", allow_special=False), fmt.end]
    assert turn_reward(fmt, call, plain) == 0  # answered from memory instead of calling


def test_stories_are_inserted_before_tool_exchanges_and_are_not_scored(fmt):
    story = [Message.user("Tell me a story."), Message.assistant("Once upon a time. The end.")]
    d = generate_dialogues(1, seed=4)[0]
    mixed = insert_stories(d, [story], random.Random(0))
    assert len(mixed.messages) > len(d.messages) and mixed.meta["mixed"]
    for i in mixed.meta["unscored"]:
        assert mixed.messages[i].content == story[1].content  # the story's answer
    flags = scored_turns(mixed)
    assert flags.count(False) == len(mixed.meta["unscored"])
    assert len(build_cases(fmt, [mixed])[1]) == len(build_cases(fmt, [d])[1])  # same graded turns
    cases = mixed_cases(fmt, 20, 5, [story])
    assert cases and all(c.index > 0 for c in cases)
