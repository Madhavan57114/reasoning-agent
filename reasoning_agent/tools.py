"""Deterministic tools used by the executor (to state calculations) and the
verifier (to re-compute them).

The LLM never gets to run arbitrary code. It writes calculations as small
expressions such as ``duration("14:30", "18:05")`` or ``3 + 3 * 2``; these are
parsed with :mod:`ast` and evaluated against a whitelist of operators and
functions. Anything else (attribute access, names, imports, lambdas, ...) is
rejected.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Callable

MINUTES_PER_DAY = 24 * 60


class ToolError(ValueError):
    """Raised when an expression is invalid or uses something not allowed."""


# --------------------------------------------------------------------------- #
# Time helpers
# --------------------------------------------------------------------------- #
_TIME_RE = re.compile(
    r"^\s*(?P<h>\d{1,2})(?:[:.](?P<m>\d{2}))?\s*(?P<ampm>[ap]\.?m\.?)?\s*$",
    re.IGNORECASE,
)


def to_minutes(t: str) -> int:
    """Parse a clock time ("14:30", "9:05", "2:30 pm", "2pm") into minutes after midnight."""
    if not isinstance(t, str):
        raise ToolError(f"time must be a string like '14:30', got {t!r}")
    match = _TIME_RE.match(t)
    if not match:
        raise ToolError(f"cannot parse time {t!r}")
    hours = int(match.group("h"))
    minutes = int(match.group("m") or 0)
    ampm = (match.group("ampm") or "").lower().replace(".", "")
    if ampm:
        if not 1 <= hours <= 12:
            raise ToolError(f"invalid 12-hour time {t!r}")
        hours = hours % 12 + (12 if ampm == "pm" else 0)
    if not (0 <= hours <= 24 and 0 <= minutes < 60) or (hours == 24 and minutes):
        raise ToolError(f"invalid time {t!r}")
    return hours * 60 + minutes


def from_minutes(m: float) -> str:
    """Minutes after midnight -> "HH:MM" (wraps around midnight)."""
    m = int(round(m)) % MINUTES_PER_DAY
    return f"{m // 60:02d}:{m % 60:02d}"


def duration(start: str, end: str) -> int:
    """Minutes from ``start`` to ``end``. If ``end`` is earlier than ``start``
    the interval is assumed to cross midnight (e.g. 23:15 -> 01:40 = 145)."""
    s, e = to_minutes(start), to_minutes(end)
    return e - s if e >= s else e + MINUTES_PER_DAY - s


def add_minutes(t: str, minutes: float) -> str:
    """Clock time ``t`` plus ``minutes`` (negative allowed), as "HH:MM"."""
    return from_minutes(to_minutes(t) + minutes)


def fmt_duration(minutes: float) -> str:
    """215 -> "3 hours 35 minutes"."""
    total = int(round(minutes))
    sign = "-" if total < 0 else ""
    h, m = divmod(abs(total), 60)
    parts = []
    if h:
        parts.append(f"{h} hour{'s' if h != 1 else ''}")
    if m or not h:
        parts.append(f"{m} minute{'s' if m != 1 else ''}")
    return sign + " ".join(parts)


def fits(start: str, end: str, needed_minutes: float) -> bool:
    """True if the slot start-end is at least ``needed_minutes`` long."""
    return duration(start, end) >= needed_minutes


# --------------------------------------------------------------------------- #
# Safe expression evaluator
# --------------------------------------------------------------------------- #
_BIN_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}
_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

FUNCTIONS: dict[str, Callable[..., Any]] = {
    # time
    "to_minutes": to_minutes,
    "from_minutes": from_minutes,
    "duration": duration,
    "add_minutes": add_minutes,
    "fmt_duration": fmt_duration,
    "fits": fits,
    # math
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "floor": math.floor,
    "ceil": math.ceil,
    "sqrt": math.sqrt,
    "int": int,
    "float": float,
}

_MAX_POW = 100
_MAX_LEN = 500


def safe_eval(expr: str) -> Any:
    """Evaluate a whitelisted arithmetic / time expression.

    >>> safe_eval('3 + 3 * 2')
    9
    >>> safe_eval('duration("14:30", "18:05")')
    215
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ToolError("empty expression")
    if len(expr) > _MAX_LEN:
        raise ToolError("expression too long")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"syntax error in {expr!r}: {exc.msg}") from None
    return _eval(tree.body)


def _eval(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)):
            return node.value
        raise ToolError(f"constant {node.value!r} not allowed")
    if isinstance(node, ast.Name) and node.id in ("True", "False"):
        return node.id == "True"
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e) for e in node.elts]
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW:
            raise ToolError("exponent too large")
        try:
            return _BIN_OPS[type(node.op)](left, right)
        except (ZeroDivisionError, TypeError) as exc:
            raise ToolError(str(exc)) from None
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Compare):
        left = _eval(node.left)
        for op, comp in zip(node.ops, node.comparators):
            if type(op) not in _CMP_OPS:
                raise ToolError("comparison not allowed")
            right = _eval(comp)
            if not _CMP_OPS[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.BoolOp):
        values = [_eval(v) for v in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            name = getattr(node.func, "id", ast.dump(node.func))
            raise ToolError(f"function {name!r} is not allowed")
        if node.keywords:
            raise ToolError("keyword arguments are not allowed")
        args = [_eval(a) for a in node.args]
        try:
            return FUNCTIONS[node.func.id](*args)
        except ToolError:
            raise
        except Exception as exc:  # bad argument types etc.
            raise ToolError(f"{node.func.id}{tuple(args)} failed: {exc}") from None
    raise ToolError(f"syntax {type(node).__name__} is not allowed")


TOOL_DOCS = """\
Allowed in calculation expressions:
  arithmetic: + - * / // % **, comparisons (< <= == >= > !=), and/or/not, lists [..]
  to_minutes("HH:MM") -> minutes after midnight      from_minutes(m) -> "HH:MM"
  duration("HH:MM", "HH:MM") -> minutes (wraps past midnight if end < start)
  add_minutes("HH:MM", m) -> "HH:MM"                 fmt_duration(m) -> "3 hours 35 minutes"
  fits("HH:MM", "HH:MM", m) -> true if slot length >= m minutes
  abs round min max sum floor ceil sqrt int float"""
