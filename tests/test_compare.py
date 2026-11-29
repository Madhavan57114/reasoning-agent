import pytest

from reasoning_agent.compare import results_match, to_number, values_match


@pytest.mark.parametrize("raw,num", [
    (9, 9.0), ("9", 9.0), ("$1,500.50", 1500.5), ("215 minutes", 215.0), ("0.05", 0.05), (True, None), ("abc", None),
])
def test_to_number(raw, num):
    assert to_number(raw) == num


@pytest.mark.parametrize("a,b,t,expected", [
    (215, "215", "duration", True),
    (0.05, 0.1, "money", False),
    (8.4, 8.40, "money", True),
    (33.3333, 33.333, "number", True),
    ("22:05", "10:05 pm", "time", True),
    (["11:00–12:00"], ["11:00 - 12:00"], "list", True),          # en dash vs hyphen
    (["13:15-14:00", "16:30-17:30"], ["16:30-17:30", "13:15-14:00"], "list", True),  # order-insensitive
    (["11:00-12:00"], ["09:45-10:30", "11:00-12:00"], "list", False),
    (True, "yes", "boolean", True),
    ("Paris", "paris.", "text", True),
    ("Paris", "Lyon", "text", None),   # undecidable in code -> LLM verifier decides
    (None, 3, "count", None),
])
def test_values_match(a, b, t, expected):
    assert values_match(a, b, t) is expected


def test_results_match():
    assert results_match(6, 6)
    assert results_match("6", 6)
    assert not results_match(10, 9)
    assert results_match(False, False)
    assert results_match("3 hours 35 minutes", "3 hours 35 minutes")
    assert results_match(0.333, 1 / 3)
