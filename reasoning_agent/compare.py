"""Type-aware comparison of answers.

Both the executor and the independent solver report a canonical
``final_value`` for the plan's ``answer_type``. Comparing those values in code
(instead of comparing free-text answers) makes the "re-solve and compare"
check deterministic for everything except free text.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .tools import ToolError, to_minutes

NUMERIC_TYPES = {"number", "count", "money", "duration"}
_DASHES = re.compile(r"\s*[‐-―−-]\s*")


def to_number(value: Any) -> float | None:
    """Best-effort conversion of 9, "9", "$1,500.50", "215 minutes" to float."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace(",", "").replace("$", "").strip()
        try:
            return float(cleaned)
        except ValueError:
            pass
        # leading number followed by a unit word, e.g. "215 minutes", "12 apples"
        match = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*[a-zA-Z%]*", cleaned)
        return float(match.group(1)) if match else None
    return None


def numbers_close(a: float, b: float, rel: float = 1e-3, abs_tol: float = 0.011) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_tol)


def normalize_text(value: Any) -> str:
    text = str(value).strip().lower()
    text = _DASHES.sub("-", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .")


def _as_list(value: Any) -> list[Any] | None:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        parts = [p for p in re.split(r"[;,]|\band\b", value) if p.strip()]
        return parts or None
    return None


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    text = normalize_text(value)
    if text in {"true", "yes", "y"}:
        return True
    if text in {"false", "no", "n"}:
        return False
    return None


def values_match(a: Any, b: Any, answer_type: str) -> bool | None:
    """Compare two canonical values.

    Returns True/False when the comparison can be decided in code, or None when
    it cannot (free text, unparseable values); the caller then falls back to the
    LLM verifier's judgement.
    """
    if a is None or b is None:
        return None
    if answer_type in NUMERIC_TYPES:
        x, y = to_number(a), to_number(b)
        if x is None or y is None:
            return None
        return numbers_close(x, y)
    if answer_type == "time":
        try:
            return to_minutes(str(a)) == to_minutes(str(b))
        except ToolError:
            return None
    if answer_type == "boolean":
        x, y = _as_bool(a), _as_bool(b)
        return None if x is None or y is None else x == y
    if answer_type == "list":
        x, y = _as_list(a), _as_list(b)
        if x is None or y is None:
            return None
        return sorted(normalize_text(i) for i in x) == sorted(normalize_text(i) for i in y)
    # free text
    return True if normalize_text(a) == normalize_text(b) else None


def results_match(claimed: Any, actual: Any) -> bool:
    """Does an executor's claimed calculation result equal the recomputed one?"""
    if isinstance(actual, bool) or isinstance(claimed, bool):
        return _as_bool(claimed) == _as_bool(actual)
    if isinstance(actual, (int, float)):
        c = to_number(claimed)
        return c is not None and numbers_close(c, float(actual))
    if isinstance(actual, list):
        lst = _as_list(claimed)
        return lst is not None and [normalize_text(i) for i in lst] == [normalize_text(i) for i in actual]
    return normalize_text(claimed) == normalize_text(actual)
