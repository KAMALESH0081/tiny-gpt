"""The four tools the assistant can call: calculator, unit converter, date, search (Phase 9).

They do double duty. The synthetic training dialogues (``posttrain/synth.py``) run every call
through these functions to get the true tool result, so the data can never disagree with the tools;
and the agent loop (Phase 11) runs the very same code when the trained model asks for a call.

Rules of the road
  * A tool never raises into the conversation: a bad call returns the text ``error: ...`` and the
    model is trained to explain it ("I can't divide by zero").
  * The calculator parses with ``ast`` and walks only numbers, + - * / ** and parentheses. Python's
    ``eval`` would run anything the model (or a user) typed, so it is never used.
  * A call is a JSON object ``{"name": ..., "arguments": {...}}``; ``check_call`` is the one
    place that says what a well-formed call looks like, and the evaluation uses it too.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NO_RESULTS = "No results found."

# tool name -> the argument names a call must have (``date`` also needs its operation's own, below)
TOOL_ARGS: dict[str, tuple[str, ...]] = {
    "calculator": ("expression",),
    "convert": ("value", "from_unit", "to_unit"),
    "date": ("op",),
    "search": ("query",),
}
DATE_OPS: dict[str, tuple[str, ...]] = {
    "today": (),
    "weekday": ("date",),
    "days_between": ("start", "end"),
    "add_days": ("date", "days"),
}


class ToolError(Exception):
    """A call the tool cannot answer; its message becomes ``error: <message>``."""


def fmt_number(x: float | int) -> str:
    """Whole numbers as plain digits, everything else with up to 10 significant digits (so that
    0.1 + 0.2 prints as 0.3, not 0.30000000000000004)."""
    if isinstance(x, int) and abs(x) < 10**15:
        return str(x)
    try:
        x = float(x)
    except OverflowError:  # an int with hundreds of digits
        raise ToolError("number too large") from None
    if not math.isfinite(x):
        raise ToolError("number too large")
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    return f"{x:.10g}"


# ---------------------------------------------------------------------------- calculator
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def _walk(node: ast.AST) -> float | int | complex:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _walk(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        a, b = _walk(node.left), _walk(node.right)
        if isinstance(node.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
            raise ToolError("number too large")  # 9 ** 9 ** 9 must not hang the program
        try:
            return _BINARY[type(node.op)](a, b)
        except ZeroDivisionError:
            raise ToolError("division by zero") from None
        except OverflowError:
            raise ToolError("number too large") from None
    raise ToolError("invalid expression")


def calculator(expression: str) -> str:
    try:
        result = _walk(ast.parse(expression.strip(), mode="eval").body)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ToolError("invalid expression") from None
    if isinstance(result, complex):  # (-8) ** 0.5
        raise ToolError("invalid expression")
    return fmt_number(result)


# ---------------------------------------------------------------------------- unit converter
# name as written in a call -> (category, size in the category's base unit, singular, plural).
# Temperature has no single "size": it is an offset as well as a scale, handled separately.
UNITS: dict[str, tuple[str, float, str, str]] = {
    "mm": ("length", 0.001, "millimeter", "millimeters"),
    "cm": ("length", 0.01, "centimeter", "centimeters"),
    "m": ("length", 1.0, "meter", "meters"),
    "km": ("length", 1000.0, "kilometer", "kilometers"),
    "in": ("length", 0.0254, "inch", "inches"),
    "ft": ("length", 0.3048, "foot", "feet"),
    "yd": ("length", 0.9144, "yard", "yards"),
    "mi": ("length", 1609.344, "mile", "miles"),
    "g": ("mass", 0.001, "gram", "grams"),
    "kg": ("mass", 1.0, "kilogram", "kilograms"),
    "oz": ("mass", 0.028349523125, "ounce", "ounces"),
    "lb": ("mass", 0.45359237, "pound", "pounds"),
    "mL": ("volume", 0.001, "milliliter", "milliliters"),
    "L": ("volume", 1.0, "liter", "liters"),
    "cup": ("volume", 0.2365882365, "cup", "cups"),
    "gal": ("volume", 3.785411784, "gallon", "gallons"),
    "s": ("time", 1.0, "second", "seconds"),
    "min": ("time", 60.0, "minute", "minutes"),
    "h": ("time", 3600.0, "hour", "hours"),
    "day": ("time", 86400.0, "day", "days"),
    "C": ("temperature", 0.0, "celsius", "celsius"),
    "F": ("temperature", 0.0, "fahrenheit", "fahrenheit"),
    "K": ("temperature", 0.0, "kelvin", "kelvin"),
}
# every spelling we accept (lower-case) -> the name used in calls and results
_UNIT_LOOKUP = {"lbs": "lb"}
for _name, (_cat, _size, _singular, _plural) in UNITS.items():
    for _word in (_name, _singular, _plural):
        _UNIT_LOOKUP.setdefault(_word.lower(), _name)
        _UNIT_LOOKUP.setdefault(
            _word.lower().replace("meter", "metre").replace("liter", "litre"), _name
        )


def canonical_unit(text: str) -> str:
    key = str(text).strip().lower().replace("°", "").replace("degrees ", "").replace("degree ", "")
    if key not in _UNIT_LOOKUP:
        raise ToolError(f"unknown unit '{text}'")
    return _UNIT_LOOKUP[key]


def _to_celsius(v: float, unit: str) -> float:
    return {"C": v, "F": (v - 32) * 5 / 9, "K": v - 273.15}[unit]


def _from_celsius(v: float, unit: str) -> float:
    return {"C": v, "F": v * 9 / 5 + 32, "K": v + 273.15}[unit]


def _short(x: float) -> float:
    """Keep 4 significant digits but at least 2 decimals: 37.7777 -> 37.78, 0.039370 -> 0.03937."""
    if x == 0:
        return 0.0
    return round(x, max(3 - math.floor(math.log10(abs(x))), 2))


def convert(value: float, from_unit: str, to_unit: str) -> str:
    src, dst = canonical_unit(from_unit), canonical_unit(to_unit)
    if UNITS[src][0] != UNITS[dst][0]:
        raise ToolError(f"cannot convert {UNITS[src][0]} to {UNITS[dst][0]}")
    if UNITS[src][0] == "temperature":
        out = _from_celsius(_to_celsius(float(value), src), dst)
    else:
        out = value * UNITS[src][1] / UNITS[dst][1]
    return f"{fmt_number(_short(out))} {dst}"


# ---------------------------------------------------------------------------- date
def _parse_date(text: str) -> date:
    try:
        return date.fromisoformat(text.strip())
    except ValueError:
        raise ToolError(f"invalid date '{text}', use YYYY-MM-DD") from None


def _dated(d: date) -> str:
    return f"{d.isoformat()} ({WEEKDAYS[d.weekday()]})"


def date_tool(op: str, today: date, **kw) -> str:
    """``today`` is the date the conversation happens on: a parameter, because the training data
    fixes it per dialogue and the live agent passes the real one."""
    if op == "today":
        return _dated(today)
    if op == "weekday":
        return WEEKDAYS[_parse_date(kw["date"]).weekday()]
    if op == "days_between":
        return str((_parse_date(kw["end"]) - _parse_date(kw["start"])).days)
    if op == "add_days":
        if abs(kw["days"]) > 36500:
            raise ToolError("too many days")
        try:
            return _dated(_parse_date(kw["date"]) + timedelta(days=kw["days"]))
        except OverflowError:
            raise ToolError("date out of range") from None
    raise ToolError(f"unknown date operation '{op}'")


# ---------------------------------------------------------------------------- search
# little function words that carry no meaning for a match ("what is the capital of ...")
_STOP_WORDS = (
    "a an the of is are was were in on at to for from by with and or what which who whom whose "
    "when where how many much does do did tell me about please s"
)
_STOP = frozenset(_STOP_WORDS.split())


def _stem(word: str) -> str:
    """Crude suffix stripping so "bees" matches "bee" and "end" matches "ended". Both sides of a
    match go through the same function, so a wrong-looking stem ("string" -> "str") is harmless."""
    if len(word) > 4 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 3 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def terms(text: str) -> frozenset[str]:
    """The content words of a text: lower-case alphanumerics, no function words, stemmed."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return frozenset(_stem(w) for w in words if w not in _STOP)


@dataclass
class KnowledgeBase:
    """One-sentence facts plus the stub that searches them. There is no network and no ranking
    model: a fact matches when every content word of the query occurs in it (ignoring plural and
    -ed/-ing endings), and the (at most ``limit``) shortest matches come back. That rule is simple
    enough to predict by hand, which is what lets the training data say exactly what the tool
    will answer."""

    facts: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._terms = [terms(f) for f in self.facts]

    def search(self, query: str, limit: int = 2) -> str:
        q = terms(query)
        if not q:
            return NO_RESULTS
        hits = [f for f, t in zip(self.facts, self._terms, strict=True) if q <= t]
        return "\n".join(sorted(hits, key=lambda f: (len(f), f))[:limit]) or NO_RESULTS


# ---------------------------------------------------------------------------- calls
@dataclass
class ToolEnv:
    """What a call can see: today's date and the facts the search tool looks through."""

    today: date = field(default_factory=date.today)
    kb: KnowledgeBase = field(default_factory=KnowledgeBase)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict


def call_text(name: str, arguments: dict) -> str:
    """The exact JSON the model is trained to write after ``<|tool_call|>``."""
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


def parse_call(text: str) -> ToolCall | None:
    """JSON text -> ToolCall, or None if it is not an object with a name and an arguments dict."""
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None
    if not isinstance(obj.get("arguments"), dict):
        return None
    return ToolCall(obj["name"], obj["arguments"])


def _arg_ok(key: str, value: object) -> bool:
    if isinstance(value, bool):
        return False
    if key == "value":
        return isinstance(value, (int, float))
    if key == "days":
        return isinstance(value, int)
    return isinstance(value, str)


def check_call(call: ToolCall) -> str | None:
    """None if the call is well formed (known tool, exactly its arguments, right types), else
    what is wrong with it."""
    if call.name not in TOOL_ARGS:
        return f"unknown tool '{call.name}'"
    want = set(TOOL_ARGS[call.name])
    if call.name == "date":
        op = call.arguments.get("op")
        if not isinstance(op, str) or op not in DATE_OPS:
            return f"unknown date operation '{op}'"
        want |= set(DATE_OPS[op])
    if set(call.arguments) != want:
        return f"arguments {sorted(call.arguments)} instead of {sorted(want)}"
    for key, value in call.arguments.items():
        if not _arg_ok(key, value):
            return f"argument '{key}' has the wrong type"
    return None


def run_tool(call: ToolCall, env: ToolEnv) -> str:
    """Execute a call; any failure comes back as ``error: <what went wrong>``."""
    problem = check_call(call)
    if problem:
        return f"error: {problem}"
    a = call.arguments
    try:
        if call.name == "calculator":
            return calculator(a["expression"])
        if call.name == "convert":
            return convert(a["value"], a["from_unit"], a["to_unit"])
        if call.name == "date":
            return date_tool(today=env.today, **a)
        return env.kb.search(a["query"])
    except ToolError as e:
        return f"error: {e}"
