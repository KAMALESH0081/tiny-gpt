"""The chat format: how a conversation becomes token ids, and which of them the loss trains on.

A conversation is a list of ``Message``s. It is turned into ids *directly*: we place the special
ids ourselves and only the message text goes through the tokenizer. Two reasons:
  * a user who types ``<|end|>`` cannot forge a control token (text is encoded with
    ``allow_special=False``), and
  * no BPE merge can straddle a role token, so training and live chat see identical ids.

    <|system|> ... <|end|>
    <|user|> ... <|end|>
    <|assistant|> answer text <|end|>
    <|assistant|> <|tool_call|> {"name": "calculator", "arguments": {...}} <|end|>
    <|tool_result|> 391 <|end|>

The loss mask follows one rule: **train on what the assistant has to produce**. That is its text
(or its call, including the ``<|tool_call|>`` marker, whose presence IS the decision to use a tool)
and the closing ``<|end|>`` (learning to stop). Not trained: system, user and tool-result turns
(the assistant never writes them) and the ``<|assistant|>`` token itself, because at chat time the
program appends it to ask for the next turn, exactly as ``prompt`` does here.

This is the usual "train on completions only" recipe (InstructGPT, Ouyang et al. 2022, and every
open SFT codebase since): the model should spend its capacity on writing answers, not on
predicting the user's side of the dialogue.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from tinygpt.agent.tools import call_text
from tinygpt.tokenizer import BPETokenizer

# One constant system prompt for every conversation: the model learns the four tool names from it
# and from the examples, and the agent loop (Phase 11) sends the very same text.
SYSTEM_PROMPT = (
    "You are a helpful assistant. You can call these tools: calculator(expression), "
    "convert(value, from_unit, to_unit), date(op, ...), search(query). "
    "Call a tool when you need an exact number, a date or a fact; otherwise just answer."
)
ROLES = ("system", "user", "assistant", "tool")


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant" | "tool" (a tool's result)
    content: str  # the text; for an assistant tool call, the call's JSON
    is_call: bool = False  # an assistant turn that is a tool call

    @classmethod
    def system(cls, text: str = SYSTEM_PROMPT) -> Message:
        return cls("system", text)

    @classmethod
    def user(cls, text: str) -> Message:
        return cls("user", text)

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls("assistant", text)

    @classmethod
    def call(cls, name: str, arguments: dict) -> Message:
        return cls("assistant", call_text(name, arguments), is_call=True)

    @classmethod
    def result(cls, text: str) -> Message:
        return cls("tool", text)


def check_messages(messages: Sequence[Message]) -> None:
    """Raise ValueError unless the conversation is well formed: known roles, a system message only
    first, and every tool call immediately followed by its result (and results only there)."""
    after_call = False
    for i, m in enumerate(messages):
        if m.role not in ROLES:
            raise ValueError(f"unknown role {m.role!r}")
        if m.role == "system" and i != 0:
            raise ValueError("a system message can only come first")
        if m.is_call and m.role != "assistant":
            raise ValueError("only an assistant message can be a tool call")
        if (m.role == "tool") != after_call:
            raise ValueError("a tool result must directly follow a tool call, and only there")
        after_call = m.is_call
    if after_call:
        raise ValueError("the conversation ends with a tool call that has no result")


def trained_spans(mask: Sequence[int]) -> list[tuple[int, int]]:
    """[start, end) of every run of 1s in a loss mask: one run per assistant turn."""
    spans, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            spans.append((start, i))
            start = None
    if start is not None:
        spans.append((start, len(mask)))
    return spans


@dataclass
class Rendered:
    ids: list[int]
    mask: list[int]  # 1 where the loss trains on this token (predicting it from what precedes)

    def turns(self) -> list[tuple[list[int], list[int]]]:
        """(prefix, target) for every assistant turn: the prefix is all the ids before the turn,
        ending with ``<|assistant|>``; the target is what the model should write next. Teacher
        forcing on the gold prefix is how the evaluation (and DPO, later) cut a conversation up."""
        return [(self.ids[:s], self.ids[s:e]) for s, e in trained_spans(self.mask)]


@dataclass(frozen=True)
class Turn:
    """What the model wrote for one assistant turn, decoded."""

    kind: str  # "text" or "call"
    text: str  # the answer, or the call's JSON (not yet validated)
    finished: bool  # False: it ran out of tokens before writing <|end|>


class ChatFormat:
    def __init__(self, tok: BPETokenizer):
        self.tok = tok
        ids = tok.special_to_id
        self.system = ids["<|system|>"]
        self.user = ids["<|user|>"]
        self.assistant = ids["<|assistant|>"]
        self.tool_call = ids["<|tool_call|>"]
        self.tool_result = ids["<|tool_result|>"]
        self.end = ids["<|end|>"]

    def _turn(self, m: Message) -> tuple[list[int], list[int]]:
        body = self.tok.encode(m.content, allow_special=False)
        if m.role == "assistant":
            marker = [self.tool_call] if m.is_call else []
            ids = [self.assistant, *marker, *body, self.end]
            return ids, [0] + [1] * (len(ids) - 1)  # not the <|assistant|> prompt token
        role_id = {"system": self.system, "user": self.user, "tool": self.tool_result}[m.role]
        ids = [role_id, *body, self.end]
        return ids, [0] * len(ids)

    def render(self, messages: Sequence[Message]) -> Rendered:
        check_messages(messages)
        ids: list[int] = []
        mask: list[int] = []
        for m in messages:
            t_ids, t_mask = self._turn(m)
            ids += t_ids
            mask += t_mask
        return Rendered(ids, mask)

    def prompt(self, messages: Sequence[Message]) -> list[int]:
        """The ids to feed the model so that its next token starts an assistant turn."""
        return [*self.render(messages).ids, self.assistant]

    def parse_turn(self, ids: Sequence[int]) -> Turn:
        """Generated ids (everything after ``<|assistant|>``) -> Turn."""
        ids = list(ids)
        finished = self.end in ids
        if finished:
            ids = ids[: ids.index(self.end)]
        if ids and ids[0] == self.tool_call:
            return Turn("call", self.tok.decode(ids[1:]), finished)
        return Turn("text", self.tok.decode(ids), finished)
