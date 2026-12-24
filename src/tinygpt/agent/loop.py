"""The agent loop: write a turn, run the tool call it contains, feed the result back, go on.

    <|assistant|> text <|end|>                              -> done, the text is the answer
    <|assistant|> <|tool_call|>{json}<|end|>                -> run the tool, append
    <|tool_result|>result<|end|>, then the model writes the next turn (at most ``max_rounds`` calls)

This is the loop of Phase 11 in its smallest form, pulled forward so the SFT model can be tried in
the web UI (D-024). The tools are the very functions that wrote the training data's results
(``agent.tools``), so what the model learned to expect is what it gets.

``Agent.run`` yields the events of the UI's streaming protocol (see ``agent.wire``): ``text`` deltas
as the tokens arrive, then ``tool_call`` / ``tool_result`` pairs. It never raises for a bad model
output: a malformed call becomes a visible note, a call with wrong arguments is run anyway (the
tool answers ``error: ...`` and the model was trained to explain that).
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator, Sequence

import torch

from tinygpt.agent.facts import REAL_FACTS
from tinygpt.agent.tools import KnowledgeBase, ToolEnv, parse_call, run_tool
from tinygpt.inference.sampling import sample_logits
from tinygpt.model import GPT
from tinygpt.posttrain.chat import ChatFormat, Message


class PromptTooLong(ValueError):
    """The newest message alone does not fit in the model's context."""


class Agent:
    def __init__(
        self,
        model: GPT,
        fmt: ChatFormat,
        *,
        kb: KnowledgeBase | None = None,
        max_rounds: int = 4,
        max_new_tokens: int = 300,
        temperature: float = 0.7,
        top_k: int | None = 40,
    ):
        self.model = model.eval()
        self.fmt = fmt
        self.kb = kb if kb is not None else KnowledgeBase([f.sentence for f in REAL_FACTS])
        self.max_rounds = max_rounds
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k

    # ------------------------------------------------------------------ writing one turn
    @torch.no_grad()
    def _tokens(self, messages: Sequence[Message]) -> Iterator[int]:
        """Token ids of the assistant's next turn, one at a time, up to and including <|end|>.

        The first token is greedy: it decides between a tool call and an answer, and a sampled
        coin flip there would sometimes answer a sum from memory. A tool call is then greedy to
        its end (JSON has no room for creativity); an answer is sampled, because greedy decoding
        of a story repeats itself."""
        prompt = self.fmt.prompt(messages)
        room = min(self.max_new_tokens, self.model.cfg.seq_len - len(prompt))
        device = self.model.final_norm.weight.device
        step = torch.tensor([prompt], device=device)
        cache = self.model.new_cache(1)
        first = None
        for i in range(room):
            logits, _ = self.model(step, cache=cache, last_only=True)
            greedy = i == 0 or first == self.fmt.tool_call
            t = 0.0 if greedy else self.temperature
            tok = int(sample_logits(logits[:, -1], t, self.top_k)[0])
            first = tok if i == 0 else first
            yield tok
            if tok == self.fmt.end:
                return
            step = torch.tensor([[tok]], device=device)

    def _fit(self, messages: list[Message]) -> list[Message]:
        """Drop the oldest exchanges until the prompt leaves room for a reply. The system prompt
        stays; the history after it always starts at a user message."""
        budget = self.model.cfg.seq_len - self.max_new_tokens
        while len(self.fmt.prompt(messages)) > budget:
            rest = messages[1:]
            nxt = next((i for i, m in enumerate(rest) if i > 0 and m.role == "user"), None)
            if nxt is None:
                raise PromptTooLong("this message is too long for the model's context")
            messages = [messages[0], *rest[nxt:]]
        return messages

    # ------------------------------------------------------------------ the loop
    def run(self, history: Sequence[Message], env: ToolEnv | None = None) -> Iterator[dict]:
        """``history``: the conversation without the system prompt, ending with a user message.
        ``env``: the date and facts the tools see (the evaluation passes a frozen one)."""
        env = env or ToolEnv(kb=self.kb)  # today's date is read now, per request
        messages = [Message.system(), *history]
        for rounds in range(self.max_rounds + 1):
            messages = self._fit(messages)
            ids: list[int] = []
            sent = ""
            for tok in self._tokens(messages):
                ids.append(tok)
                if ids[0] == self.fmt.tool_call or tok == self.fmt.end:
                    continue  # a call is shown whole, when it is complete
                text = self.fmt.tok.decode(ids)
                # a character cut in the middle of its bytes decodes to U+FFFD: wait for the rest
                if text.startswith(sent) and not text.endswith("\ufffd") and len(text) > len(sent):
                    yield {"type": "text", "delta": text[len(sent) :]}
                    sent = text
            turn = self.fmt.parse_turn(ids)
            if turn.kind == "text":
                if turn.text.startswith(sent) and len(turn.text) > len(sent):
                    yield {"type": "text", "delta": turn.text[len(sent) :]}
                return
            call = parse_call(turn.text)
            if call is None or not turn.finished:
                note = f"(the model wrote a broken tool call: {turn.text})"
                yield {"type": "text", "delta": note}
                return
            if rounds == self.max_rounds:
                yield {"type": "text", "delta": f"(stopped after {self.max_rounds} tool calls)"}
                return
            result = run_tool(call, env)
            call_id = f"call_{uuid.uuid4().hex[:8]}"
            yield {"type": "tool_call", "id": call_id, "name": call.name, "args": call.arguments}
            yield {"type": "tool_result", "id": call_id, "result": result}
            messages += [Message.call(call.name, call.arguments), Message.result(result)]


__all__ = ["Agent", "PromptTooLong"]
