import pytest

from reasoning_agent.tools import (
    ToolError, add_minutes, duration, fits, fmt_duration, safe_eval, to_minutes,
)


@pytest.mark.parametrize("text,minutes", [
    ("14:30", 870), ("9:05", 545), ("00:00", 0), ("2:30 pm", 870),
    ("12am", 0), ("12:15 PM", 735), ("7.45", 465), ("24:00", 1440),
])
def test_to_minutes(text, minutes):
    assert to_minutes(text) == minutes


@pytest.mark.parametrize("bad", ["25:00", "10:60", "13pm", "noon", "", "24:30"])
def test_to_minutes_rejects_invalid(bad):
    with pytest.raises(ToolError):
        to_minutes(bad)


def test_duration_same_day_and_overnight():
    assert duration("14:30", "18:05") == 215
    assert duration("23:15", "01:40") == 145  # crosses midnight
    assert duration("10:00", "10:00") == 0


def test_add_minutes_wraps():
    assert add_minutes("19:45", 140) == "22:05"
    assert add_minutes("23:30", 45) == "00:15"
    assert add_minutes("00:10", -20) == "23:50"


def test_fmt_duration():
    assert fmt_duration(215) == "3 hours 35 minutes"
    assert fmt_duration(60) == "1 hour"
    assert fmt_duration(1) == "1 minute"
    assert fmt_duration(0) == "0 minutes"


def test_fits_is_inclusive():
    assert fits("11:00", "12:00", 60) is True
    assert fits("09:45", "10:30", 60) is False


@pytest.mark.parametrize("expr,value", [
    ("3 + 3 * 2", 9),
    ("(1.10 - 1.00) / 2", pytest.approx(0.05)),
    ("200 * 1.1 * 0.9", pytest.approx(198)),
    ('duration("14:30", "18:05")', 215),
    ('fits("13:15", "14:00", 45) and fits("16:30", "17:30", 45)', True),
    ("max(3, 7) - min(2, 9)", 5),
    ("[1, 2, 3]", [1, 2, 3]),
    ("-5 + abs(-2)", -3),
    ("17 - 3 + 1", 15),
])
def test_safe_eval(expr, value):
    assert safe_eval(expr) == value


@pytest.mark.parametrize("evil", [
    "__import__('os').system('echo hi')",
    "open('/etc/passwd').read()",
    "(1).__class__",
    "red * 2",               # bare names are not allowed
    "lambda: 1",
    "[x for x in range(3)]",
    "2 ** 1000",             # exponent limit
    "print(1)",
    "round(2.5, ndigits=0)",  # keyword args not allowed
])
def test_safe_eval_rejects_unsafe(evil):
    with pytest.raises(ToolError):
        safe_eval(evil)


def test_safe_eval_division_by_zero_is_tool_error():
    with pytest.raises(ToolError):
        safe_eval("1 / 0")
