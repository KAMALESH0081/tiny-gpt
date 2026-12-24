"""The prompts of Phase 10: assistant turns to be sampled and scored, from our own generators.

Two pools, both built only from the *training* side of the data (the generator's training
phrasings, the training stories), so the frozen held-out sets of Phase 9 stay unseen:
  * ``tool_cases``: turns of the same synthetic tool dialogues as SFT, but with a new seed;
  * ``mixed_cases``: the same dialogues with one or two story exchanges inserted before a tool
    exchange. This is the failure seen in the chat UI (story, then a sum, then a story): SFT never
    showed the model a conversation that changes subject, and a verifiable reward can still tell
    whether the tool call after the story is right.
"""

from __future__ import annotations

import random
from pathlib import Path

from tinygpt.eval.tool_eval import Case, build_cases
from tinygpt.posttrain.chat import ChatFormat, Message
from tinygpt.posttrain.real_data import parse_stories, story_dialogue
from tinygpt.posttrain.synth import Dialogue, generate

MAX_STORY_CHARS = 1400  # about 330 tokens: a story that leaves room for a tool exchange after it


def read_story_exchanges(path: str | Path, limit: int | None = None) -> list[list[Message]]:
    """[user request, assistant story] pairs from a TinyStoriesInstruct file (no system message)."""
    recs = parse_stories(Path(path).read_text(encoding="utf-8"))
    pairs = [story_dialogue(r)[1:] for r in recs if len(r["Story"]) <= MAX_STORY_CHARS]
    return pairs[:limit] if limit else pairs


def insert_stories(d: Dialogue, stories: list[list[Message]], rng: random.Random) -> Dialogue:
    """``d`` with one or two story exchanges placed before some of its exchanges (never at the end:
    a story with no tool turn after it would score nothing). Their assistant turns are marked
    ``unscored`` in the meta: they are context, not something to grade."""
    starts = [i for i, m in enumerate(d.messages) if m.role == "user"]
    at = set(rng.sample(starts, min(len(starts), rng.choice((1, 2)))))
    msgs: list[Message] = []
    unscored: list[int] = []
    for i, m in enumerate(d.messages):
        if i in at:
            story = rng.choice(stories)
            unscored.append(len(msgs) + 1)
            msgs += story
        msgs.append(m)
    return Dialogue(msgs, {**d.meta, "unscored": unscored, "mixed": True})


def mixed_dialogues(
    n: int, seed: int, stories: list[list[Message]], heldout: bool = False
) -> list[Dialogue]:
    rng = random.Random(seed + 10_000)
    return [insert_stories(d, stories, rng) for d in generate(n, seed, heldout)]


def fits(fmt: ChatFormat, d: Dialogue, seq_len: int, room: int = 120) -> bool:
    """Is there room in the context for the whole dialogue and a generated turn after it?"""
    return len(fmt.render(d.messages).ids) + room <= seq_len


def tool_cases(fmt: ChatFormat, n: int, seed: int) -> list[Case]:
    return build_cases(fmt, generate(n, seed))[1]


def mixed_cases(
    fmt: ChatFormat, n: int, seed: int, stories: list[list[Message]], seq_len: int = 1024
) -> list[Case]:
    """Scored turns that come after a story (turns before it are ordinary tool turns)."""
    dialogues = [d for d in mixed_dialogues(n, seed, stories) if fits(fmt, d, seq_len)]
    cases = []
    for d in dialogues:
        first = min(d.meta["unscored"])
        cases += [c for c in build_cases(fmt, [d])[1] if c.index > first]
    return cases


def training_pools(
    fmt: ChatFormat, stories: list[list[Message]], n_tool: int = 3000, n_mixed: int = 6000
) -> tuple[list[Case], list[Case]]:
    """The two pools, with fixed seeds 4 and 5 (SFT used 1; the frozen evaluations 2 and 3)."""
    return tool_cases(fmt, n_tool, seed=4), mixed_cases(fmt, n_mixed, 5, stories)


def draw(pools: tuple[list[Case], list[Case]], mixed_frac: float, rng: random.Random) -> Case:
    """One prompt: from the mixed pool with probability ``mixed_frac``, else from the tool pool."""
    return rng.choice(pools[1] if rng.random() < mixed_frac else pools[0])
