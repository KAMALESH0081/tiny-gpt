"""The agent's four tools (Phase 9): known answers, safety of the calculator, call checking."""

from __future__ import annotations

from datetime import date

import pytest

from tinygpt.agent.tools import (
    NO_RESULTS,
    KnowledgeBase,
    ToolCall,
    ToolEnv,
    ToolError,
    calculator,
    call_text,
    check_call,
    convert,
    parse_call,
    run_tool,
)

ENV = ToolEnv(
    today=date(2026, 12, 23),
    kb=KnowledgeBase(
        [
            "The capital of France is Paris.",
            "The capital of Japan is Tokyo.",
            "Paris is on the river Seine.",
        ]
    ),
)


def call(name, **arguments):
    return ToolCall(name, arguments)


# ------------------------------------------------------------------ calculator
@pytest.mark.parametrize(
    "expr, want",
    [
        ("17 * 23", "391"),
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("2 ** 10", "1024"),
        ("2 ** 3 ** 2", "512"),  # ** is right-associative, as in Python and in maths
        ("10 - 2 - 3", "5"),
        ("-3 + 5", "2"),
        ("7 / 2", "3.5"),
        ("8 / 2", "4"),  # a whole result prints without ".0"
        ("0.1 + 0.2", "0.3"),  # float noise is rounded away
        ("1 / 3", "0.3333333333"),
        ("100 * 1.15", "115"),
        ("  12 + 30  ", "42"),
    ],
)
def test_calculator_answers(expr, want):
    assert calculator(expr) == want


@pytest.mark.parametrize(
    "expr, message",
    [
        ("1 / 0", "division by zero"),
        ("0 ** -1", "division by zero"),
        ("9 ** 9 ** 9", "number too large"),
        ("10 ** 400", "number too large"),
        ("1e308 * 10", "number too large"),
        ("(-8) ** 0.5", "invalid expression"),
        ("2 +", "invalid expression"),
        ("", "invalid expression"),
        ("abs(3)", "invalid expression"),
        ("x + 1", "invalid expression"),
        ("'a' * 3", "invalid expression"),
        ("True + 1", "invalid expression"),
        ("[1, 2][0]", "invalid expression"),
        ("(1).real", "invalid expression"),
        ("__import__('os').system('echo hi')", "invalid expression"),
        ("lambda: 1", "invalid expression"),
        ("1 if True else 2", "invalid expression"),
    ],
)
def test_calculator_refuses_what_it_cannot_do(expr, message):
    with pytest.raises(ToolError, match=message):
        calculator(expr)


def test_calculator_survives_absurdly_deep_input():
    with pytest.raises(ToolError, match="invalid expression"):
        calculator("+".join(["1"] * 5000))
    with pytest.raises(ToolError, match="invalid expression"):
        calculator("(" * 5000 + "1" + ")" * 5000)


# ------------------------------------------------------------------ unit converter
@pytest.mark.parametrize(
    "value, src, dst, want",
    [
        (1, "mi", "km", "1.609 km"),
        (5, "km", "mi", "3.107 mi"),
        (100, "cm", "m", "1 m"),
        (12, "in", "ft", "1 ft"),  # 0.9999999999999999 before rounding
        (2.5, "kg", "lb", "5.512 lb"),
        (1000, "g", "kg", "1 kg"),
        (2, "h", "min", "120 min"),
        (100, "C", "F", "212 F"),
        (-40, "C", "F", "-40 F"),
        (32, "F", "C", "0 C"),
        (0, "C", "K", "273.15 K"),
        (100, "F", "C", "37.78 C"),
        (1, "gal", "L", "3.785 L"),
        (0, "km", "mi", "0 mi"),
    ],
)
def test_convert_answers(value, src, dst, want):
    assert convert(value, src, dst) == want


@pytest.mark.parametrize(
    "src, dst",
    [("pounds", "kilograms"), ("Pounds", "KG"), ("litres", "millilitres"), ("°C", "fahrenheit"),
     ("degrees Celsius", "Kelvin"), ("metres", "feet"), ("inches", "centimeters")],
)  # fmt: skip
def test_convert_accepts_everyday_spellings(src, dst):
    convert(3, src, dst)  # must not raise


def test_convert_spellings_land_on_the_same_answer():
    assert convert(3, "pounds", "kilograms") == convert(3, "lb", "kg") == "1.361 kg"


def test_convert_errors():
    with pytest.raises(ToolError, match="cannot convert length to mass"):
        convert(1, "km", "kg")
    with pytest.raises(ToolError, match="unknown unit 'parsec'"):
        convert(1, "parsec", "km")


# ------------------------------------------------------------------ date
def test_date_operations():
    def run(**a):
        return run_tool(call("date", **a), ENV)

    assert run(op="today") == "2026-12-23 (Wednesday)"
    assert run(op="weekday", date="1969-07-20") == "Sunday"  # the Moon landing
    assert run(op="weekday", date="2000-01-01") == "Saturday"
    assert run(op="days_between", start="2024-01-01", end="2024-12-31") == "365"
    assert run(op="days_between", start="2024-12-31", end="2024-01-01") == "-365"
    assert run(op="add_days", date="2024-02-28", days=2) == "2024-03-01 (Friday)"  # leap year
    assert run(op="add_days", date="2024-03-01", days=-1) == "2024-02-29 (Thursday)"
    assert (
        run(op="weekday", date="2026-13-40") == "error: invalid date '2026-13-40', use YYYY-MM-DD"
    )
    assert run(op="add_days", date="2026-01-01", days=10**6) == "error: too many days"
    assert run(op="add_days", date="9999-12-31", days=5) == "error: date out of range"


# ------------------------------------------------------------------ search
def test_search_rule_is_all_query_words_must_appear():
    kb = ENV.kb
    assert kb.search("capital of France") == "The capital of France is Paris."
    assert kb.search("What is the capital of Japan?") == "The capital of Japan is Tokyo."
    assert kb.search("capital of Peru") == NO_RESULTS  # "peru" is nowhere
    assert kb.search("the of is") == NO_RESULTS  # nothing but function words
    assert kb.search("") == NO_RESULTS


def test_search_ignores_plural_and_tense_endings():
    kb = KnowledgeBase(
        ["World War II ended in 1945.", "Bees make honey.", "The Titanic sank in 1912."]
    )
    assert kb.search("World War II end") == "World War II ended in 1945."
    assert kb.search("bee") == "Bees make honey."
    assert kb.search("making honey bees") == NO_RESULTS  # "making" -> "mak", not "make": no magic
    assert kb.search("sinking Titanic") == NO_RESULTS  # "sank" is irregular; only endings are cut


def test_search_returns_the_shortest_matches_first_and_respects_limit():
    kb = ENV.kb
    assert kb.search("Paris") == "Paris is on the river Seine.\nThe capital of France is Paris."
    assert kb.search("Paris", limit=1) == "Paris is on the river Seine."


# ------------------------------------------------------------------ calls
def test_call_text_is_the_exact_json_the_model_writes():
    text = call_text("calculator", {"expression": "17 * 23"})
    assert text == '{"name": "calculator", "arguments": {"expression": "17 * 23"}}'
    assert parse_call(text) == call("calculator", expression="17 * 23")


@pytest.mark.parametrize(
    "text",
    ["", "not json", "[1, 2]", "{}", '{"name": "calculator"}', '{"name": 3, "arguments": {}}',
     '{"name": "calculator", "arguments": [1]}'],
)  # fmt: skip
def test_parse_call_rejects_anything_that_is_not_a_call(text):
    assert parse_call(text) is None


@pytest.mark.parametrize(
    "tool_call, problem",
    [
        (call("calculator", expression="1+1"), None),
        (call("convert", value=3, from_unit="km", to_unit="mi"), None),
        (call("convert", value=2.5, from_unit="km", to_unit="mi"), None),
        (call("date", op="today"), None),
        (call("date", op="add_days", date="2026-01-01", days=3), None),
        (call("search", query="capital of France"), None),
        (call("weather", city="Paris"), "unknown tool 'weather'"),
        (call("calculator"), "arguments [] instead of ['expression']"),
        (call("calculator", expression="1", extra=2), "arguments ['expression', 'extra']"),
        (call("calculator", expression=5), "argument 'expression' has the wrong type"),
        (
            call("convert", value="3", from_unit="km", to_unit="mi"),
            "argument 'value' has the wrong type",
        ),
        (
            call("convert", value=True, from_unit="km", to_unit="mi"),
            "argument 'value' has the wrong type",
        ),
        (
            call("date", op="add_days", date="2026-01-01", days=1.5),
            "argument 'days' has the wrong type",
        ),
        (call("date", op="yesterday"), "unknown date operation 'yesterday'"),
        (call("date", op=["today"]), "unknown date operation"),
        (call("date", op="weekday"), "arguments ['op'] instead of ['date', 'op']"),
        (call("date", op="today", date="2026-01-01"), "arguments ['date', 'op'] instead of ['op']"),
    ],
)
def test_check_call(tool_call, problem):
    got = check_call(tool_call)
    assert (got is None) if problem is None else (got is not None and problem in got)


def test_run_tool_never_raises_it_reports():
    assert run_tool(call("calculator", expression="17 * 23"), ENV) == "391"
    assert run_tool(call("calculator", expression="1 / 0"), ENV) == "error: division by zero"
    assert run_tool(call("convert", value=1, from_unit="parsec", to_unit="km"), ENV) == (
        "error: unknown unit 'parsec'"
    )
    assert (
        run_tool(call("search", query="capital of France"), ENV)
        == "The capital of France is Paris."
    )
    assert run_tool(call("search", query="capital of Peru"), ENV) == NO_RESULTS
    assert run_tool(call("weather", city="Paris"), ENV) == "error: unknown tool 'weather'"
    assert run_tool(call("calculator", expression=5), ENV).startswith("error: ")
