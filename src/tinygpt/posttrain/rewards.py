"""Verifiable reward for one assistant turn (Phase 10): DPO picks its pairs with it and GRPO
optimises it. "Verifiable" means a program can decide it, with no learned judge that could be
fooled: the tools are run, the answer is compared with the tool's result.

The checks are the ones of the held-out evaluation (``eval.tool_eval.score``, D-022), so the reward
and the number we report cannot drift apart. What changes is only that they are summed:

  call turn   (gold: the model must call a tool)   0 if it does not call or never finishes;
              otherwise 0.2 valid call + 0.2 right tool + 0.6 the call returns what the gold call
              returns (the arguments are judged by their effect, as in the evaluation)
  answer turn (a tool result is in the context)    1 if it reports that result faithfully
  reply turn  (no tool needed)                     1 if it answers in text and finishes

A turn that never writes <|end|> within its token budget earns 0 in every case: an answer that
cannot stop is not an answer, and without this the cheapest policy is to ramble.
"""

from __future__ import annotations

from tinygpt.eval.tool_eval import Case, score
from tinygpt.posttrain.chat import ChatFormat


def turn_reward(fmt: ChatFormat, case: Case, written: list[int]) -> float:
    turn = fmt.parse_turn(written)
    if not turn.finished:
        return 0.0
    s = score(fmt, case, written)
    if case.kind == "call":
        if not s["decision"]:
            return 0.0
        return 0.2 * s["valid"] + 0.2 * s["name"] + 0.6 * s["result"]
    if case.kind == "answer":
        return float(s["reports"])
    return float(s["decision"] and bool(turn.text.strip()))
