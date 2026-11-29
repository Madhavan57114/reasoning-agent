"""Multi-step reasoning agent with self-checking (planner -> executor -> verifier)."""

from __future__ import annotations

from functools import lru_cache

from .orchestrator import ReasoningAgent, SolveResult

__all__ = ["ReasoningAgent", "SolveResult", "solve"]


@lru_cache(maxsize=1)
def _default_agent() -> ReasoningAgent:
    return ReasoningAgent()


def solve(question: str) -> dict:
    """Solve a word problem and return the response dict (see README for the schema)."""
    return _default_agent().solve(question)
