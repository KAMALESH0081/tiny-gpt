"""Tool-use accuracy on frozen dialogues (Phase 9).

Every assistant turn of a dialogue is one test. The model is shown the *gold* conversation up to
that turn (so an earlier mistake cannot spoil a later test), writes the turn greedily, and what it
wrote is compared with the gold turn. There are three kinds of turn:

  call    a tool call. Did it decide to call a tool? Is the call well formed (JSON, known tool,
          exactly its arguments)? The right tool? The same arguments as the gold call? And, the
          functional test, does running it give the same result as running the gold call?
  answer  the reply after a tool result. Does it report the result (the number, the fact; or
          "Sorry ..." after an error; or "I couldn't find ..." after an empty search)?
  reply   no tool needed (small talk, "I have no tool for that"). Did it stay away from tools?

``exact`` (every token equal to the gold turn) is also kept. It is stricter than the others: the
data has several valid phrasings for a reply, and "6*(24+9)" is as good a call as "6 * (24 + 9)".

A shortcut that makes this cheap: with the gold prefix fed in, greedy decoding writes the gold turn
if and only if the argmax at every position of the turn is the gold token (by induction over the
positions). One forward pass over the whole dialogue therefore decides, for all its turns at once,
which are exact; only the other turns have to be generated to see *how* they differ.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from tinygpt.agent.tools import NO_RESULTS, ToolCall, check_call, parse_call, run_tool
from tinygpt.inference import generate
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat, Message, Rendered, trained_spans
from tinygpt.posttrain.synth import MISSING_ANSWERS, Dialogue, env_for


def load_dialogues(path: str | Path) -> list[Dialogue]:
    """Read a frozen evaluation set written by scripts/prepare_sft.py."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    return [Dialogue([Message(**m) for m in r["messages"]], r["meta"]) for r in rows]


@dataclass
class Case:
    """One assistant turn to be written."""

    prefix: list[int]  # the gold ids before the turn, ending with <|assistant|>
    gold: list[int]  # the gold turn, ending with <|end|>
    kind: str  # "call" | "answer" | "reply"
    call: ToolCall | None  # the gold call (kind == "call")
    result: str | None  # the tool result the turn has to report (kind == "answer")
    meta: dict  # the dialogue's tool state: today's date and the facts to search
    index: int = -1  # position of the turn's message in its dialogue


def scored_turns(d: Dialogue) -> list[bool]:
    """One flag per assistant turn: False for the turns a mixed conversation only uses as context
    (a story written earlier; ``meta["unscored"]`` lists their message indices, Phase 10)."""
    skip = set(d.meta.get("unscored", ()))
    return [i not in skip for i, m in enumerate(d.messages) if m.role == "assistant"]


def build_cases(fmt: ChatFormat, dialogues: list[Dialogue]) -> tuple[list[Rendered], list[Case]]:
    """The rendered dialogues and, flattened in order, one Case per scored assistant turn."""
    rendered = [fmt.render(d.messages) for d in dialogues]
    cases = []
    for d, r in zip(dialogues, rendered, strict=True):
        at = [i for i, m in enumerate(d.messages) if m.role == "assistant"]
        for i, (prefix, gold), keep in zip(at, r.turns(), scored_turns(d), strict=True):
            if not keep:
                continue
            m, before = d.messages[i], d.messages[i - 1]
            kind = "call" if m.is_call else "answer" if before.role == "tool" else "reply"
            call = parse_call(m.content) if m.is_call else None
            result = before.content if kind == "answer" else None
            cases.append(Case(prefix, gold, kind, call, result, d.meta, i))
    return rendered, cases


def reports(result: str, text: str) -> bool:
    """Does this answer report the tool result faithfully?"""
    if result.startswith("error:"):
        return text.startswith("Sorry")
    if result == NO_RESULTS:
        return text in MISSING_ANSWERS
    return result in text


def score(fmt: ChatFormat, case: Case, written: list[int]) -> dict[str, bool]:
    """Compare the ids the model wrote (up to and including <|end|>) with the case's gold turn."""
    turn = fmt.parse_turn(written)
    called = turn.kind == "call"
    s = {"exact": written == case.gold, "decision": called == (case.kind == "call")}
    if case.kind == "call":
        call = parse_call(turn.text) if called and turn.finished else None
        valid = call is not None and check_call(call) is None
        env = env_for(case.meta)
        s["valid"] = valid
        s["name"] = call is not None and call.name == case.call.name
        s["args"] = call == case.call
        s["result"] = valid and run_tool(call, env) == run_tool(case.call, env)
    elif case.kind == "answer":
        s["reports"] = turn.finished and not called and reports(case.result, turn.text)
    return s


@torch.no_grad()
def exact_turns(
    model: GPT, rendered: list[Rendered], device: torch.device, batch_size: int = 8
) -> list[list[bool]]:
    """For every dialogue and every assistant turn: does greedy decoding from the gold prefix
    write the gold turn? One forward pass per batch (see the module docstring)."""
    model.eval()
    out: list[list[bool]] = [[] for _ in rendered]
    order = sorted(range(len(rendered)), key=lambda i: len(rendered[i].ids))  # similar lengths
    for b in range(0, len(order), batch_size):
        batch = order[b : b + batch_size]
        x = torch.zeros(len(batch), max(len(rendered[i].ids) for i in batch), dtype=torch.long)
        for row, i in enumerate(batch):  # right padding: attention is causal, so it changes nothing
            x[row, : len(rendered[i].ids)] = torch.tensor(rendered[i].ids)
        guess = model(x.to(device))[0].argmax(-1).cpu()  # guess[:, j] is the model's token j + 1
        for row, i in enumerate(batch):
            ids = torch.tensor(rendered[i].ids)
            out[i] = [
                bool((guess[row, s - 1 : e - 1] == ids[s:e]).all())
                for s, e in trained_spans(rendered[i].mask)
            ]
    return out


@torch.no_grad()
def write_turn(
    model: GPT, fmt: ChatFormat, case: Case, device: torch.device, slack: int = 24
) -> list[int]:
    """Greedy decoding of one turn. It gets the gold length plus ``slack`` tokens to finish: a turn
    that runs on that much longer than the answer has failed anyway, and a model that never writes
    <|end|> must not cost a full-length generation per case."""
    room = min(len(case.gold) + slack, model.cfg.seq_len - len(case.prefix))
    prompt = torch.tensor([case.prefix], device=device)
    new = generate(model, prompt, room, temperature=0.0, eos_id=fmt.end)[0, len(case.prefix) :]
    new = new.tolist()
    return new[: new.index(fmt.end) + 1] if fmt.end in new else new


def evaluate_tools(
    model: GPT,
    fmt: ChatFormat,
    dialogues: list[Dialogue],
    device: torch.device,
    verbose: bool = False,
) -> dict:
    """Run the whole evaluation; returns the report as plain numbers (JSON-serializable)."""
    rendered, cases = build_cases(fmt, dialogues)
    flags = exact_turns(model, rendered, device)
    keep = [scored_turns(d) for d in dialogues]
    flags = [
        [f for f, k in zip(fl, ks, strict=True) if k] for fl, ks in zip(flags, keep, strict=True)
    ]
    exact = [f for per_dialogue in flags for f in per_dialogue]
    scores = []
    for n, (case, ok) in enumerate(zip(cases, exact, strict=True)):
        written = case.gold if ok else write_turn(model, fmt, case, device)
        scores.append(score(fmt, case, written))
        if verbose and n % 25 == 0:
            print(f"\r  turn {n + 1}/{len(cases)}", end="", flush=True)
    if verbose:
        print()

    def mean(rows: list[dict], key: str) -> float:
        return sum(r[key] for r in rows) / len(rows)

    report: dict = {
        "dialogues": len(dialogues),
        "turns": len(cases),
        "dialogue_exact": sum(all(f) for f in flags) / len(flags),
    }
    for kind in ("call", "answer", "reply"):
        rows = [s for c, s in zip(cases, scores, strict=True) if c.kind == kind]
        report[kind] = {"n": len(rows), **{k: mean(rows, k) for k in rows[0]}} if rows else {"n": 0}
    by_tool = {}
    for name in sorted({c.call.name for c in cases if c.call}):
        rows = [s for c, s in zip(cases, scores, strict=True) if c.call and c.call.name == name]
        by_tool[name] = {"n": len(rows), **{k: mean(rows, k) for k in ("valid", "args", "result")}}
    report["by_tool"] = by_tool
    return report


def format_report(title: str, rep: dict) -> str:
    """The report as a small text table."""
    lines = [f"{title}: {rep['dialogues']} dialogues, {rep['turns']} assistant turns, "
             f"{100 * rep['dialogue_exact']:.1f}% of dialogues reproduced exactly"]  # fmt: skip
    names = {
        "call": ("decision", "valid", "name", "args", "result", "exact"),
        "answer": ("decision", "reports", "exact"),
        "reply": ("decision", "exact"),
    }
    for kind, keys in names.items():
        r = rep[kind]
        if r["n"]:
            cells = "  ".join(f"{k} {100 * r[k]:5.1f}%" for k in keys)
            lines.append(f"  {kind:6s} n={r['n']:<5d} {cells}")
    for name, r in rep["by_tool"].items():
        lines.append(f"    {name:11s} n={r['n']:<5d} valid {100 * r['valid']:5.1f}%  "
                     f"args {100 * r['args']:5.1f}%  result {100 * r['result']:5.1f}%")  # fmt: skip
    return "\n".join(lines)
