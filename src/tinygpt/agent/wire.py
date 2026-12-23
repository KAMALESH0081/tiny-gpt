"""The web UI's JSON conversation format -> chat ``Message`` objects (the UI is ``tiny_gpt_react``).

The UI sends the whole conversation on every request. A user turn is a list of text parts; an
assistant turn is a list of parts in arrival order, each a text part or a tool call that carries
its result. The model's template wants every tool call as its own assistant message followed by
the result, and answers as plain assistant messages, so one UI turn becomes several messages.
"""

from __future__ import annotations

import json

from tinygpt.posttrain.chat import Message


def _text(parts: list[dict]) -> str:
    return "".join(p.get("text", "") for p in parts if p.get("type") == "text")


def messages_from_turns(turns: list[dict]) -> list[Message]:
    """Raises ValueError for a conversation the agent cannot answer (empty, or not ending with a
    user message)."""
    out: list[Message] = []
    for turn in turns:
        parts = turn.get("content") or []
        if turn.get("role") == "user":
            out.append(Message.user(_text(parts)))
            continue
        for p in parts:
            if p.get("type") == "text" and p.get("text"):
                out.append(Message.assistant(p["text"]))
            elif p.get("type") == "tool_call" and p.get("result") is not None:
                # a call without a result was cut off (the user pressed stop): the template has no
                # place for it, so it is left out
                result = p["result"]
                out.append(Message.call(p["name"], p.get("args") or {}))
                text = result if isinstance(result, str) else json.dumps(result)
                out.append(Message.result(text))
    if not out or out[-1].role != "user":
        raise ValueError("the conversation must end with a user message")
    return out
