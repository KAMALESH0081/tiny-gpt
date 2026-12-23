"""Synthetic tool-use dialogues for supervised fine-tuning (Phase 9).

What the model has to learn from these (Toolformer, Schick et al. 2023, and every function-calling
fine-tune since: the format is easy, the *decision* and the *copying* are the point):
  * when a request needs a tool and when it does not (small talk, things we have no tool for);
  * which tool, and its arguments in exact JSON (calculator expression, units, ISO dates, a query);
  * to read the tool's answer and report it faithfully, including "error: ..." and "No results".

Every tool result in a dialogue comes from running the real tools (``agent/tools.py``), never from
a hand-written string, and ``verify`` replays a finished dialogue through them to prove it.

Held-out evaluation. ``Gen(seed, heldout=True)`` writes the same kinds of dialogue with phrasings
the training generator never uses (``*_HELD`` lists) and with entities the training data never
contains (fictional names whose crc32 falls in a reserved bucket, 1 in 5 of the real facts), so
the evaluation measures generalisation and not memory. The entities are fictional on purpose: the
model cannot know "the capital of Zorbia", so a correct answer proves it read the tool result.

Everything is a pure function of the seed (``random.Random``), so a dataset is reproducible.
"""

from __future__ import annotations

import random
import zlib
from dataclasses import dataclass
from datetime import date, timedelta

from tinygpt.agent.facts import REAL_FACTS, Fact
from tinygpt.agent.tools import (
    NO_RESULTS,
    UNITS,
    KnowledgeBase,
    ToolCall,
    ToolEnv,
    parse_call,
    run_tool,
)
from tinygpt.posttrain.chat import Message


def _words(s: str, sep: str | None = None) -> list[str]:
    return s.split(sep)


MONTHS = _words(
    "January February March April May June July August September October November December"
)
ONES = _words("zero one two three four five six seven eight nine ten eleven twelve thirteen "
              "fourteen fifteen sixteen seventeen eighteen nineteen")  # fmt: skip
TENS = _words("_ _ twenty thirty forty fifty sixty seventy eighty ninety")

CAPABILITIES = "I can do calculations, unit conversions, dates and fact lookups."
CATEGORIES: dict[str, list[str]] = {}
for _sym, _info in UNITS.items():
    CATEGORIES.setdefault(_info[0], []).append(_sym)
TEMP_NAMES = {"C": "Celsius", "F": "Fahrenheit", "K": "Kelvin"}


def number_words(n: int) -> str:
    """0..99 in English: 17 -> seventeen, 23 -> twenty-three."""
    if n < 20:
        return ONES[n]
    tens, ones = divmod(n, 10)
    return TENS[tens] + (f"-{ONES[ones]}" if ones else "")


def lower_first(s: str) -> str:
    return s[:1].lower() + s[1:]


def is_held(text: str) -> bool:
    """The reserved 1-in-5 bucket of names and facts: never used by the training generator."""
    return zlib.crc32(text.encode()) % 5 == 0


# --------------------------------------------------------------------------- phrasings
# Each *_TRAIN list is used to build the training data, each *_HELD list only for held-out tests.
WRAP_TRAIN = ["{q}"] * 5 + [
    "Hey, {l}",
    "Please tell me: {l}",
    "Quick question: {l}",
    "Can you help? {q}",
]
WRAP_HELD = ["Could you answer this: {l}", "Question: {q}", "Just curious: {l}", "{q} Thanks!"]

EXPR_TRAIN = ["What is {e}?", "Calculate {e}.", "{e} = ?", "Compute {e}.", "How much is {e}?"]
EXPR_HELD = ["Please work out {e}.", "Solve {e}.", "Tell me what {e} comes to."]
WORD_TRAIN = [
    "What is {a} {w} {b}?",
    "How much is {a} {w} {b}?",
    "what's {a} {w} {b}",
    "Compute {a} {w} {b}.",
]
WORD_HELD = ["Quick question: {a} {w} {b}?", "Tell me {a} {w} {b}.", "Work out {a} {w} {b}."]
PCT_TRAIN = ["What is {p}% of {n}?", "Calculate {p} percent of {n}.", "How much is {p}% of {n}?"]
PCT_HELD = ["Find {p}% of {n}.", "{p} percent of {n}?"]
SQ_TRAIN = ["What is {a} squared?", "Calculate {a} squared.", "{a} squared = ?"]
SQ_HELD = ["Find the square of {a}."]
CU_TRAIN = ["What is {a} cubed?", "Calculate {a} cubed."]
CU_HELD = ["Find the cube of {a}."]
PW_TRAIN = ["What is {a} to the power of {b}?", "Calculate {a} to the power of {b}.", "{a}^{b} = ?"]
PW_HELD = ["Work out {a} raised to the power {b}."]
CALC_ANSWERS = ["{e} = {r}.", "The answer is {r}.", "{e} is {r}.", "That comes to {r}."]
FOLLOW_CALC_TRAIN = {
    "*": ["Now multiply that by {n}.", "Times {n}, please.", "Multiply the result by {n}."],
    "+": ["Now add {n}.", "Add {n} to that.", "Plus {n}, please."],
    "-": ["Now subtract {n}.", "Take away {n} from that.", "Minus {n}, please."],
    "/": ["Now divide that by {n}.", "Divide the result by {n}.", "Split that by {n}."],
}  # fmt: skip
FOLLOW_CALC_HELD = {
    "*": ["Take that and multiply it by {n}."], "+": ["What if I add {n} to it?"],
    "-": ["Okay, now minus {n}."], "/": ["What if I divide it by {n}?"],
}  # fmt: skip

CONV_TRAIN = ["How many {to} is {v} {frm}?", "Convert {v} {frm} to {to}.",
              "What is {v} {frm} in {to}?", "{v} {frm} to {to}?",
              "Can you convert {v} {frm} into {to}?"]  # fmt: skip
CONV_HELD = ["I have {v} {frm}. How much is that in {to}?", "Express {v} {frm} in {to}.",
             "Please change {v} {frm} into {to}."]  # fmt: skip
CONV_ANSWERS = ["{v} {frm} is {r}.", "{v} {frm} is about {r}.", "That's {r}."]
FOLLOW_CONV_TRAIN = ["And in {to}?", "What about {to}?", "How about {to}?"]
FOLLOW_CONV_HELD = ["Now in {to}, please.", "Okay, and {to}?"]
VALUES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50, 60, 75, 100, 150, 200, 250, 500,
          1000, 0.5, 1.5, 2.5, 3.5, 7.5, 12.5]  # fmt: skip
TEMPS = [-40, -10, 0, 5, 10, 15, 20, 25, 30, 37, 40, 50, 70, 98.6, 100, 180, 212, 350, 450]

TODAY_TRAIN = [
    "What is today's date?",
    "What day is it today?",
    "What's the date today?",
    "Tell me today's date.",
]
TODAY_HELD = ["Can you tell me what today's date is?", "Which day is it today?"]
WEEKDAY_TRAIN = [
    "What day of the week is {d}?",
    "Which day of the week is {d}?",
    "{d} is on which weekday?",
]
WEEKDAY_HELD = ["On what day of the week does {d} fall?", "Can you tell me the weekday of {d}?"]
BETWEEN_TRAIN = ["How many days are there between {d1} and {d2}?",
                 "How many days from {d1} to {d2}?",
                 "How many days is it from {d1} until {d2}?"]  # fmt: skip
BETWEEN_HELD = [
    "Count the days from {d1} until {d2}.",
    "What is the number of days between {d1} and {d2}?",
]
ADD_TRAIN = ["What date is {n} days {dir} {d}?", "What is the date {n} days {dir} {d}?",
             "{n} days {dir} {d}: what date is that?"]  # fmt: skip
ADD_HELD = ["Give me the date that is {n} days {dir} {d}.", "Which date is {n} days {dir} {d}?"]
UNTIL_TRAIN = ["How many days until {event}?", "How many days are left until {event}?",
               "How long until {event}? Give me the days."]  # fmt: skip
UNTIL_HELD = ["How many days remain before {event}?", "Count the days to {event} from today."]
EVENTS_TRAIN = {"Christmas": (12, 25), "New Year's Day": (1, 1), "Halloween": (10, 31),
                "Valentine's Day": (2, 14)}  # fmt: skip
EVENTS_HELD = {"Independence Day": (7, 4), "Groundhog Day": (2, 2), "Earth Day": (4, 22)}

SEARCH_ANSWERS = ["{s}"] * 3 + ["According to my search: {s}", "I found this: {s}"]
MISSING_ANSWERS = ["I couldn't find anything about that.",
                   "Sorry, my search found nothing on that.",
                   "I don't have information about that."]  # fmt: skip
FOLLOW_SEARCH_TRAIN = ["What about {x}?", "And {x}?", "How about {x}?"]
FOLLOW_SEARCH_HELD = ["Same question for {x}?", "Okay, and {x}?"]

GREET_TRAIN = {
    "Hi": 0, "Hello": 0, "Hey": 0, "Hi there!": 0, "Hello!": 0, "Good morning!": 0,
    "Hey, how are you?": 1, "Hi, how's it going?": 1,
}  # fmt: skip
GREET_HELD = {"Howdy!": 0, "Good evening!": 0, "Hello there, how are you doing?": 1}
GREET_ANSWERS = [["Hello! How can I help you today?", "Hi there! What can I do for you?",
                  "Hey! What can I help you with?"],
                 ["I'm doing well, thank you! How can I help you today?",
                  "Pretty good, thanks for asking! What can I do for you?"]]  # fmt: skip
THANKS_TRAIN = ["Thanks!", "Thank you!", "Thanks a lot.", "That helps, thank you."]
THANKS_HELD = ["Great, thanks.", "Much appreciated!"]
THANKS_ANSWERS = ["You're welcome!", "Happy to help!", "Glad I could help!"]
BYE_TRAIN = ["Bye!", "Goodbye", "See you later!", "That's all, bye."]
BYE_HELD = ["Talk to you later!", "I have to go now, goodbye."]
BYE_ANSWERS = ["Goodbye! Have a great day.", "Bye! Come back any time.", "See you later!"]
ABOUT_TRAIN = ["Who are you?", "What are you?", "What's your name?"]
ABOUT_HELD = ["Can you introduce yourself?", "Tell me about yourself."]
ABOUT_ANSWER = ("I'm a small language model, built from scratch to chat and to use a few tools. "
                + CAPABILITIES)  # fmt: skip
CAN_TRAIN = ["What can you do?", "How can you help me?", "What tools do you have?"]
CAN_HELD = ["What are you able to help with?", "Which tools can you use?"]
UNSUPPORTED_TRAIN = [
    ("What is the weather in {city}?", "the weather"),
    ("Will it rain tomorrow in {city}?", "the weather"),
    ("What is the latest news?", "the news"), ("What is the price of Apple stock?", "stock prices"),
    ("Send an email to my boss.", "email"), ("Set an alarm for 7 am.", "alarms"),
    ("Play some music.", "music"), ("Book me a flight to {city}.", "flight booking"),
]  # fmt: skip
UNSUPPORTED_HELD = [
    ("How is the weather in {city} today?", "the weather"),
    ("Translate 'good morning' into French.", "translation"),
    ("What movies are showing tonight?", "movie times"),
    ("How is the traffic on my way home?", "traffic"),
]  # fmt: skip
UNSUPPORTED_ANSWERS = ["I don't have a tool for {t}. " + CAPABILITIES,
                       "Sorry, I can't help with {t}. " + CAPABILITIES]  # fmt: skip
CITIES = ["Paris", "Tokyo", "Madrid", "Cairo", "Toronto", "Sydney", "Berlin", "Lima"]

KINDS = [("calc", 22), ("convert", 14), ("date", 12), ("until", 3), ("search", 20), ("missing", 4),
         ("chat", 10), ("unsupported", 4), ("error", 6)]  # fmt: skip
FOLLOWS = {"calc": "calc_follow", "convert": "convert_follow", "capital": "capital_follow"}
FOLLOW_CHANCE = 0.35  # when the previous exchange allows a follow-up ("and in meters?")
OPEN_WITH_GREETING, END_WITH_GOODBYE = 0.12, 0.08
METHODS = {"calc": "calc", "convert": "convert", "date": "date_exchange", "until": "until",
           "search": "search", "missing": "missing_exchange", "chat": "chat",
           "unsupported": "unsupported", "error": "error"}  # fmt: skip
EXCHANGES = [(1, 40), (2, 30), (3, 20), (4, 10)]  # number of exchanges in a conversation

# --------------------------------------------------------------------------- invented names
_ON = _words("b br d dr f fl g gr k kr l m n p pr r s sk t tr v z th sh ch")
_VOW = ["a", "e", "i", "o", "u", "ai", "ou", "ea"]
_FIRST = _words("Mira Tobias Elena Jonas Priya Marcus Lena Omar Sofia Daniel Anya Felix Nadia "
                "Oscar Hana Victor Isla Leon Zara Hugo")  # fmt: skip
_THINGS = _words("pocket lantern|sky compass|water clock|wind kettle|sun mirror|echo bell|"
                 "river lamp|star map|salt boat|cloud net|thunder drum|moon spoon",
                 "|")  # fmt: skip


def _syl(r: random.Random) -> str:
    return r.choice(_ON) + r.choice(_VOW)


def make_country(r: random.Random) -> str:
    return (_syl(r) + _syl(r)).capitalize() + r.choice(["ia", "land", "stan", "nia", "ora", "ika"])


def make_city(r: random.Random) -> str:
    suffix = [
        "ton",
        "ville",
        "burg",
        "mere",
        "ford",
        "dale",
        "port",
        "vale",
        "grad",
        "polis",
        "ham",
    ]
    return (_syl(r) + r.choice(suffix)).capitalize()


def make_river(r: random.Random) -> str:
    return (_syl(r) + _syl(r)).capitalize()


def make_person(r: random.Random) -> str:
    surname = (_syl(r) + _syl(r)).capitalize() + r.choice(["son", "berg", "man", "ski", "ov", "er"])
    return f"{r.choice(_FIRST)} {surname}"


# --------------------------------------------------------------------------- dialogues
@dataclass
class Ex:
    """One exchange (user turn, optional tool calls, final answer) and what a follow-up may use."""

    kind: str
    messages: list[Message]
    memo: dict


@dataclass
class Dialogue:
    messages: list[Message]
    meta: dict  # today, heldout, kinds, kb: what is needed to replay the tools


def env_for(meta: dict) -> ToolEnv:
    return ToolEnv(date.fromisoformat(meta["today"]), KnowledgeBase(list(meta["kb"])))


def verify(d: Dialogue) -> bool:
    """Replay every tool call of the dialogue through the real tools: True if every recorded result
    is exactly what they return now (so training data can never disagree with the tools)."""
    env = env_for(d.meta)
    for i, m in enumerate(d.messages):
        if m.is_call:
            call = parse_call(m.content)
            if call is None or run_tool(call, env) != d.messages[i + 1].content:
                return False
    return True


class Gen:
    """A reproducible stream of dialogues. ``heldout`` selects the reserved phrasings/entities."""

    def __init__(self, seed: int, heldout: bool = False) -> None:
        self.rng = random.Random(seed)
        self.heldout = heldout
        self.real = [f for f in REAL_FACTS if is_held(f.sentence) == heldout]
        self.real_capitals = [f for f in self.real if f.query.startswith("capital of ")]
        self.begin()

    def begin(self) -> None:
        """Start a conversation: its date, and a small knowledge base for the search tool (three
        real facts as distractors; each question asked adds the fact that answers it)."""
        self.today = date(2025, 1, 1) + timedelta(days=self.rng.randint(0, 3 * 365))
        self.kb = [f.sentence for f in self.rng.sample(self.real, 3)]
        self.env = ToolEnv(self.today, KnowledgeBase(list(self.kb)))
        self.missing: set[str] = set()  # facts asked about but deliberately absent from the kb
        self.turns = 0  # exchanges so far in this conversation

    # ------------------------------------------------------------ small helpers
    def pick(self, train: list, held: list):
        return self.rng.choice(held if self.heldout else train)

    def ask(self, question: str) -> Message:
        wrapper = self.pick(WRAP_TRAIN, WRAP_HELD)
        return Message.user(wrapper.format(q=question, l=lower_first(question)))

    def name(self, make) -> str:
        """A fresh invented name from the right side of the train / held-out split."""
        while True:
            n = make(self.rng)
            if is_held(n) == self.heldout:
                return n

    def date_text(self, d: date) -> str:
        if self.rng.random() < 0.85:
            return d.isoformat()
        if self.heldout:
            return f"{d.day} {MONTHS[d.month - 1]} {d.year}"
        return f"{MONTHS[d.month - 1]} {d.day}, {d.year}"

    def rand_date(self) -> date:
        return date(2000, 1, 1) + timedelta(days=self.rng.randint(0, 365 * 35))

    def tool(self, name: str, **args) -> tuple[list[Message], str]:
        result = run_tool(ToolCall(name, args), self.env)
        return [Message.call(name, args), Message.result(result)], result

    def add_fact(self, sentence: str) -> None:
        if sentence not in self.kb:
            self.kb.append(sentence)
            self.env.kb = KnowledgeBase(list(self.kb))

    # ------------------------------------------------------------ calculator
    def calc(self) -> Ex:
        r = self.rng
        kind = r.choices(["add", "sub", "mul", "div", "pct", "sq", "cu", "pw", "expr"],
                         [18, 14, 20, 12, 8, 4, 2, 4, 18])[0]  # fmt: skip
        big = r.random() < 0.25
        a = b = None
        if kind == "add":
            a, b = r.randint(1, 9999 if big else 999), r.randint(1, 9999 if big else 999)
        elif kind == "sub":
            a = r.randint(2, 9999 if big else 999)
            b = r.randint(1, a - 1)
        elif kind == "mul":
            a, b = r.randint(2, 999 if big else 99), r.randint(2, 20 if big else 99)
        elif kind == "div":
            b = r.choice([2, 3, 4, 5, 6, 8, 10, 12, 20, 25])
            a = b * r.randint(2, 500)
            if r.random() < 0.2:  # a result with a few decimals, never a repeating one
                b, a = r.choice([2, 4, 5, 8, 20, 25]), r.randint(1, 999)
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}.get(kind)
        if sym:
            expr = f"{a} {sym} {b}"
            if r.random() < 0.45:  # in words: "seventeen times twenty-three"
                word = {"+": "plus", "-": "minus", "*": "times", "/": "divided by"}[sym]
                spell = a < 100 and b < 100 and r.random() < 0.2
                text = self.pick(WORD_TRAIN, WORD_HELD).format(
                    a=number_words(a) if spell else a, b=number_words(b) if spell else b, w=word
                )
            else:
                text = self.pick(EXPR_TRAIN, EXPR_HELD).format(e=expr)
        elif kind == "pct":
            p, n = r.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80]), r.randrange(10, 1010, 10)
            expr = f"{n} * {p} / 100"
            text = self.pick(PCT_TRAIN, PCT_HELD).format(p=p, n=n)
        elif kind == "sq":
            a = r.randint(2, 30)
            expr, text = f"{a} ** 2", self.pick(SQ_TRAIN, SQ_HELD).format(a=a)
        elif kind == "cu":
            a = r.randint(2, 12)
            expr, text = f"{a} ** 3", self.pick(CU_TRAIN, CU_HELD).format(a=a)
        elif kind == "pw":
            a, b = r.randint(2, 9), r.randint(2, 6)
            expr, text = f"{a} ** {b}", self.pick(PW_TRAIN, PW_HELD).format(a=a, b=b)
        else:  # a longer expression, written out as the user would type it
            a, b, c = r.randint(2, 50), r.randint(2, 50), r.randint(2, 12)
            if b >= a:
                a, b = b + 1, a
            expr = r.choice([f"({a} + {b}) * {c}", f"({a} - {b}) * {c}", f"{c} * ({a} + {b})",
                             f"{a} + {b} * {c}"])  # fmt: skip
            text = self.pick(EXPR_TRAIN, EXPR_HELD).format(e=expr)
        calls, result = self.tool("calculator", expression=expr)
        answer = r.choice(CALC_ANSWERS).format(e=expr, r=result)
        return Ex("calc", [self.ask(text), *calls, Message.assistant(answer)], {"result": result})

    def calc_follow(self, prev: Ex) -> Ex:
        r = self.rng
        sym = r.choice("+-*/")
        n = (
            r.choice([2, 4, 5, 10])
            if sym == "/"
            else r.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 50, 100])
        )
        text = r.choice((FOLLOW_CALC_HELD if self.heldout else FOLLOW_CALC_TRAIN)[sym]).format(n=n)
        expr = f"{prev.memo['result']} {sym} {n}"
        calls, result = self.tool("calculator", expression=expr)
        answer = r.choice(CALC_ANSWERS).format(e=expr, r=result)
        return Ex(
            "calc", [Message.user(text), *calls, Message.assistant(answer)], {"result": result}
        )

    # ------------------------------------------------------------ unit converter
    def unit_text(self, sym: str, v: float, symbol_style: bool) -> str:
        if symbol_style:
            return sym
        if sym in TEMP_NAMES:
            return TEMP_NAMES[sym]
        return UNITS[sym][2] if v == 1 else UNITS[sym][3]

    def convert(self) -> Ex:
        r = self.rng
        for _ in range(20):
            cat = r.choices(list(CATEGORIES), [30, 20, 15, 15, 20])[0]
            frm, to = r.sample(CATEGORIES[cat], 2)
            v = r.choice(TEMPS if cat == "temperature" else VALUES)
            calls, result = self.tool("convert", value=v, from_unit=frm, to_unit=to)
            out = float(result.split()[0])
            if out == 0 or 0.001 <= abs(out) <= 1e7:
                break
        symbols = r.random() < 0.25
        templates = CONV_HELD if self.heldout else CONV_TRAIN
        if cat == "temperature":  # "how many Celsius is ..." is not English
            templates = [t for t in templates if not t.startswith("How many")]
        text = r.choice(templates).format(v=v, frm=self.unit_text(frm, v, symbols),
                                          to=self.unit_text(to, v, symbols))  # fmt: skip
        frm_text = frm if cat == "temperature" else self.unit_text(frm, v, False)
        answer = r.choice(CONV_ANSWERS).format(v=v, frm=frm_text, r=result)
        memo = {"v": v, "frm": frm, "to": to, "cat": cat}
        return Ex("convert", [self.ask(text), *calls, Message.assistant(answer)], memo)

    def convert_follow(self, prev: Ex) -> Ex:
        r = self.rng
        m = prev.memo
        to = r.choice([u for u in CATEGORIES[m["cat"]] if u not in (m["frm"], m["to"])])
        text = r.choice(FOLLOW_CONV_HELD if self.heldout else FOLLOW_CONV_TRAIN).format(
            to=self.unit_text(to, m["v"], r.random() < 0.25)
        )
        calls, result = self.tool("convert", value=m["v"], from_unit=m["frm"], to_unit=to)
        frm = m["frm"] if m["cat"] == "temperature" else self.unit_text(m["frm"], m["v"], False)
        answer = r.choice(CONV_ANSWERS).format(v=m["v"], frm=frm, r=result)
        return Ex(
            "convert", [Message.user(text), *calls, Message.assistant(answer)], {**m, "to": to}
        )

    def convert_error(self) -> Ex:
        r = self.rng
        cat_a, cat_b = r.sample([c for c in CATEGORIES if c != "temperature"], 2)
        frm, to = r.choice(CATEGORIES[cat_a]), r.choice(CATEGORIES[cat_b])
        v = r.choice(VALUES)
        calls, _ = self.tool("convert", value=v, from_unit=frm, to_unit=to)
        text = r.choice(CONV_HELD if self.heldout else CONV_TRAIN).format(
            v=v, frm=self.unit_text(frm, v, False), to=self.unit_text(to, v, False)
        )
        answer = f"Sorry, I can't convert {cat_a} to {cat_b}."
        return Ex("error", [self.ask(text), *calls, Message.assistant(answer)], {})

    # ------------------------------------------------------------ dates
    def date_exchange(self) -> Ex:
        r = self.rng
        op = r.choices(["today", "weekday", "days_between", "add_days"], [2, 4, 3, 4])[0]
        if op == "today":
            calls, result = self.tool("date", op="today")
            text = self.ask(self.pick(TODAY_TRAIN, TODAY_HELD))
            answer = r.choice(["Today is {r}.", "It is {r}.", "The date today is {r}."]).format(
                r=result
            )
        elif op == "weekday":
            d = self.rand_date()
            calls, result = self.tool("date", op="weekday", date=d.isoformat())
            text = self.ask(self.pick(WEEKDAY_TRAIN, WEEKDAY_HELD).format(d=self.date_text(d)))
            answer = r.choice(["{d} is a {r}.", "{d} falls on a {r}.", "That is a {r}."]).format(
                d=d.isoformat(), r=result
            )
        elif op == "days_between":
            d1 = self.rand_date()
            d2 = d1 + timedelta(days=r.choice([r.randint(2, 800), r.randint(2, 4000)]))
            calls, result = self.tool(
                "date", op="days_between", start=d1.isoformat(), end=d2.isoformat()
            )
            text = self.ask(self.pick(BETWEEN_TRAIN, BETWEEN_HELD).format(
                d1=self.date_text(d1), d2=self.date_text(d2)))  # fmt: skip
            answer = r.choice(
                ["There are {r} days between {a} and {b}.", "{a} to {b} is {r} days."]
            ).format(r=result, a=d1.isoformat(), b=d2.isoformat())
        else:
            d = self.rand_date()
            n = r.randint(2, 400)
            back = r.random() < 0.25
            calls, result = self.tool(
                "date", op="add_days", date=d.isoformat(), days=-n if back else n
            )
            direction = "before" if back else "after"
            text = self.ask(
                self.pick(ADD_TRAIN, ADD_HELD).format(n=n, dir=direction, d=self.date_text(d))
            )
            answer = r.choice(["{n} days {dir} {d} is {r}.", "That would be {r}."]).format(
                n=n, dir=direction, d=d.isoformat(), r=result
            )
        return Ex("date", [text, *calls, Message.assistant(answer)], {})

    def until(self) -> Ex:
        """Two calls in one exchange: today's date first, then the days to the next occurrence."""
        r = self.rng
        events = EVENTS_HELD if self.heldout else EVENTS_TRAIN
        event = r.choice(list(events))
        month, day = events[event]
        end = date(self.today.year, month, day)
        if end <= self.today:
            end = date(self.today.year + 1, month, day)
        first, _ = self.tool("date", op="today")
        second, result = self.tool(
            "date", op="days_between", start=self.today.isoformat(), end=end.isoformat()
        )
        text = self.ask(self.pick(UNTIL_TRAIN, UNTIL_HELD).format(event=event))
        noun = "day" if result == "1" else "days"
        verb = "is" if result == "1" else "are"
        answer = f"There {verb} {result} {noun} until {event}."
        return Ex("until", [text, *first, *second, Message.assistant(answer)], {})

    def date_error(self) -> Ex:
        r = self.rng
        y = r.randint(2001, 2035)
        month, day = r.choice([(2, 30), (4, 31), (6, 31), (9, 31), (11, 31), (13, 5), (2, 29)])
        if (month, day) == (2, 29) and y % 4 == 0 and y % 100 != 0:
            y += 1
        iso = f"{y}-{month:02d}-{day:02d}"
        calls, result = self.tool("date", op="weekday", date=iso)
        text = self.ask(self.pick(WEEKDAY_TRAIN, WEEKDAY_HELD).format(d=iso))
        if not result.startswith("error"):  # a real date after all (a 29 February in a leap year)
            return Ex("date", [text, *calls, Message.assistant(f"{iso} is a {result}.")], {})
        return Ex(
            "error", [text, *calls, Message.assistant(f"Sorry, {iso} is not a valid date.")], {}
        )

    # ------------------------------------------------------------ search
    def fictional(self, relation: str | None = None) -> Fact:
        r = self.rng
        rel = (
            relation
            or r.choices(
                ["capital", "river", "founded", "population", "height", "invented", "founder"],
                [4, 1, 1, 1, 1, 1, 1],
            )[0]
        )
        if rel == "capital":
            c, city = self.name(make_country), make_city(r)
            return Fact(
                f"What is the capital of {c}?", f"capital of {c}", f"The capital of {c} is {city}."
            )
        if rel == "river":
            river, c = self.name(make_river), make_country(r)
            return Fact(f"Which country does the {river} River flow through?", f"{river} River",
                        f"The {river} River flows through {c}.")  # fmt: skip
        if rel == "founded":
            city = self.name(make_city)
            return Fact(f"When was {city} founded?", f"{city} founded",
                        f"{city} was founded in {r.randint(1200, 2000)}.")  # fmt: skip
        if rel == "population":
            city = self.name(make_city)
            return Fact(f"What is the population of {city}?", f"population of {city}",
                        f"The population of {city} is {r.randint(1200, 9_900_000)}.")  # fmt: skip
        if rel == "height":
            x = self.name(make_river)
            return Fact(f"How tall is Mount {x}?", f"height of Mount {x}",
                        f"The height of Mount {x} is {r.randint(800, 8000)} meters.")  # fmt: skip
        if rel == "invented":
            thing = r.choice(_THINGS)
            person = self.name(make_person)
            year = r.randint(1500, 1990)
            return Fact(f"Who invented the {thing}?", f"{thing} invented",
                        f"The {thing} was invented by {person} in {year}.")  # fmt: skip
        city = self.name(make_city)
        return Fact(
            f"Who founded {city}?",
            f"founder of {city}",
            f"The founder of {city} is {make_person(r)}.",
        )

    def pick_fact(self) -> Fact:
        if self.rng.random() < 0.3:
            return self.rng.choice(self.real)
        return self.fictional()

    def search_exchange(
        self, fact: Fact, question: str | None = None, kind: str = "search"
    ) -> Ex | None:
        """Ask for ``fact`` and answer from the search result; None if the stub would not return
        exactly this fact (the caller then tries another)."""
        self.add_fact(fact.sentence)
        calls, result = self.tool("search", query=fact.query)
        if result != fact.sentence:
            return None
        answer = self.rng.choice(SEARCH_ANSWERS).format(s=result)
        user = self.ask(fact.question) if question is None else Message.user(question)
        memo = {"topic": "capital"} if fact.query.startswith("capital of ") else {}
        return Ex(kind, [user, *calls, Message.assistant(answer)], memo)

    def search(self) -> Ex:
        for _ in range(20):
            fact = self.pick_fact()
            if fact.sentence not in self.missing:
                ex = self.search_exchange(fact)
                if ex:
                    return ex
        return self.chat()

    def capital_follow(self, prev: Ex) -> Ex:
        for _ in range(20):
            if self.rng.random() < 0.7:
                fact = self.fictional("capital")
            else:
                fact = self.rng.choice(self.real_capitals)
            if fact.sentence in self.missing:
                continue
            x = fact.query.removeprefix("capital of ")
            text = self.rng.choice(
                FOLLOW_SEARCH_HELD if self.heldout else FOLLOW_SEARCH_TRAIN
            ).format(x=x)
            ex = self.search_exchange(fact, question=text)
            if ex:
                return ex
        return self.chat()

    def missing_exchange(self) -> Ex:
        for _ in range(20):
            fact = self.fictional()
            if fact.sentence in self.kb:
                continue
            calls, result = self.tool("search", query=fact.query)
            if result == NO_RESULTS:
                self.missing.add(fact.sentence)
                answer = self.rng.choice(MISSING_ANSWERS)
                return Ex(
                    "missing", [self.ask(fact.question), *calls, Message.assistant(answer)], {}
                )
        return self.chat()

    # ------------------------------------------------------------ no tool
    def chat(self, kind: str | None = None) -> Ex:
        """Small talk, no tool. A greeting only opens a conversation and a goodbye only closes one
        (``conversation`` places them); in the middle it is thanks (after something), "who are
        you" or "what can you do"."""
        r = self.rng
        if kind is None:
            kind = r.choices(["thanks", "about", "can"], [3 if self.turns else 0, 1, 1])[0]
        if kind == "greet":
            text = r.choice(list(GREET_HELD if self.heldout else GREET_TRAIN))
            answer = r.choice(GREET_ANSWERS[(GREET_HELD if self.heldout else GREET_TRAIN)[text]])
        elif kind == "thanks":
            text, answer = self.pick(THANKS_TRAIN, THANKS_HELD), r.choice(THANKS_ANSWERS)
        elif kind == "bye":
            text, answer = self.pick(BYE_TRAIN, BYE_HELD), r.choice(BYE_ANSWERS)
        elif kind == "about":
            text, answer = self.pick(ABOUT_TRAIN, ABOUT_HELD), ABOUT_ANSWER
        else:
            text, answer = self.pick(CAN_TRAIN, CAN_HELD), CAPABILITIES
        return Ex("chat", [Message.user(text), Message.assistant(answer)], {})

    def unsupported(self) -> Ex:
        r = self.rng
        text, topic = self.pick(UNSUPPORTED_TRAIN, UNSUPPORTED_HELD)
        text = text.format(city=r.choice(CITIES))
        answer = r.choice(UNSUPPORTED_ANSWERS).format(t=topic)
        return Ex("unsupported", [Message.user(text), Message.assistant(answer)], {})

    def error(self) -> Ex:
        r = self.rng
        which = r.choice(["zero", "convert", "date"])
        if which == "convert":
            return self.convert_error()
        if which == "date":
            return self.date_error()
        a = r.randint(1, 999)
        expr = f"{a} / 0"
        calls, _ = self.tool("calculator", expression=expr)
        if self.heldout:
            text = r.choice([f"Please work out {expr}.", f"Tell me what {a} divided by zero is."])
        else:
            text = r.choice([f"What is {a} divided by 0?", f"Calculate {expr}.", f"{a} / 0 = ?"])
        return Ex(
            "error",
            [Message.user(text), *calls, Message.assistant("Sorry, I can't divide by zero.")],
            {},
        )

    # ------------------------------------------------------------ whole conversations
    def exchange(self, prev: Ex | None) -> Ex:
        r = self.rng
        topic = None if prev is None else prev.memo.get("topic", prev.kind)
        if topic in FOLLOWS and r.random() < FOLLOW_CHANCE:
            return getattr(self, FOLLOWS[topic])(prev)
        kind = r.choices([k for k, _ in KINDS], [w for _, w in KINDS])[0]
        return getattr(self, METHODS[kind])()

    def conversation(self) -> Dialogue:
        r = self.rng
        for _ in range(50):  # the stub could, rarely, make a later fact change an earlier search
            self.begin()
            msgs, kinds, prev = [Message.system()], [], None
            n = r.choices([n for n, _ in EXCHANGES], [w for _, w in EXCHANGES])[0]
            for i in range(n):
                if i == 0 and r.random() < OPEN_WITH_GREETING:
                    ex = self.chat("greet")
                elif i == n - 1 and i > 0 and r.random() < END_WITH_GOODBYE:
                    ex = self.chat("bye")
                else:
                    ex = self.exchange(prev)
                msgs += ex.messages
                kinds.append(ex.kind)
                prev = ex
                self.turns += 1
            d = Dialogue(msgs, {"today": self.today.isoformat(), "heldout": self.heldout,
                                "kinds": kinds, "kb": list(self.kb)})  # fmt: skip
            if verify(d):
                return d
        raise RuntimeError("could not generate a consistent dialogue")


def generate(n: int, seed: int, heldout: bool = False) -> list[Dialogue]:
    gen = Gen(seed, heldout)
    return [gen.conversation() for _ in range(n)]
