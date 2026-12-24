"""Whole-conversation evaluation of the agent (Phase 11).

``tool_eval`` tests one turn at a time after the *gold* conversation, so an earlier mistake can
never spoil a later turn. A user does not get that: the agent lives with its own earlier answers.
Here the agent (``agent.loop.Agent``, the loop the server runs) is given the dialogue's user
messages one at a time, keeps its own replies as the history, and every user turn that needed the
tools is scored:

  tool turn   the tool results the agent got equal the gold turn's results, in order (so it called
              equivalent tools with equivalent arguments), and its final text reports the last one
  reply turn  (the gold turn used no tool) it wrote text and called nothing

Story turns that a mixed dialogue only uses as context are run but not scored. A *conversation* is
a success if every scored turn is. The tools run in the dialogue's own frozen environment (its date
and facts), the same one that produced the gold results.
"""

from __future__ import annotations

import time

from tinygpt.agent.loop import Agent, PromptTooLong
from tinygpt.agent.tools import parse_call
from tinygpt.eval.tool_eval import reports, scored_turns
from tinygpt.posttrain.chat import Message
from tinygpt.posttrain.synth import Dialogue, env_for


def user_turns(d: Dialogue) -> list[dict]:
    """The dialogue split at its user messages: [{user, scored, calls, results}], where ``calls``
    and ``results`` are the gold tool calls and results the turn used (empty for a reply turn)."""
    keep = iter(scored_turns(d))
    turns: list[dict] = []
    for m in d.messages:
        if m.role == "user":
            turns.append({"user": m.content, "scored": True, "calls": [], "results": []})
        elif m.role == "assistant":
            turns[-1]["scored"] = turns[-1]["scored"] and next(keep)
            if m.is_call:
                turns[-1]["calls"].append(parse_call(m.content))
        elif m.role == "tool":
            turns[-1]["results"].append(m.content)
    return turns


def run_turn(agent: Agent, history: list[Message], env) -> dict:
    """One user turn through the agent: its events folded into text, calls and results."""
    text, calls, results = "", [], []
    try:
        for ev in agent.run(history, env):
            if ev["type"] == "text":
                text += ev["delta"]
            elif ev["type"] == "tool_call":
                calls.append((ev["name"], ev["args"]))
            elif ev["type"] == "tool_result":
                results.append(ev["result"])
    except PromptTooLong:
        pass
    return {"text": text, "calls": calls, "results": results}


def evaluate_agent(
    agent: Agent, dialogues: list[Dialogue], verbose: bool = False, limit: int = 0
) -> dict:
    """Run the dialogues through the agent; returns the report as plain numbers."""
    dialogues = dialogues[:limit] if limit else dialogues
    rows, conv_ok, t0 = [], [], time.perf_counter()
    for n, d in enumerate(dialogues):
        env, history, ok, position = env_for(d.meta), [], True, 0
        for turn in user_turns(d):
            history.append(Message.user(turn["user"]))
            got = run_turn(agent, history, env)
            for (name, args), res in zip(got["calls"], got["results"], strict=False):
                history += [Message.call(name, args), Message.result(res)]  # its own turn is
            if got["text"]:  # what the next user message follows
                history.append(Message.assistant(got["text"]))
            if not turn["scored"]:
                continue
            if turn["results"]:
                good = got["results"] == turn["results"] and reports(
                    turn["results"][-1], got["text"]
                )
            else:
                good = bool(got["text"]) and not got["calls"]
            kind = "tool" if turn["results"] else "reply"
            rows.append({"kind": kind, "ok": good, "position": position})
            position += 1
            ok = ok and good
        conv_ok.append(ok)
        if verbose and n % 10 == 0:
            print(f"\r  dialogue {n + 1}/{len(dialogues)}", end="", flush=True)
    if verbose:
        print()

    def rate(sel: list[dict]) -> float:
        return sum(r["ok"] for r in sel) / len(sel) if sel else float("nan")

    report = {
        "dialogues": len(dialogues),
        "turns": len(rows),
        "conversation_success": sum(conv_ok) / len(conv_ok),
        "turn_success": rate(rows),
        "seconds": time.perf_counter() - t0,
    }
    for kind in ("tool", "reply"):
        sel = [r for r in rows if r["kind"] == kind]
        report[kind] = {"n": len(sel), "success": rate(sel)}
    for pos in (0, 1, 2):  # does it get worse later in the conversation?
        sel = [r for r in rows if r["position"] == pos]
        report[f"turn_{pos + 1}"] = {"n": len(sel), "success": rate(sel)}
    return report
