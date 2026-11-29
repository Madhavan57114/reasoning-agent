"""Phase 1 - Planner: question -> structured plan (no solving)."""

from __future__ import annotations

from .llm.base import LLMClient
from .prompts import load_prompt
from .schemas import Plan
from .structured import CallRecord, call_structured


class Planner:
    def __init__(self, llm: LLMClient, model: str | None = None) -> None:
        self.llm = llm
        self.model = model
        self.prompt = load_prompt("planner")

    def plan(self, question: str, feedback: str = "", temperature: float = 0.0) -> tuple[Plan, CallRecord]:
        system, user = self.prompt.render(question=question, feedback=_feedback_block(feedback))
        return call_structured(
            self.llm, Plan, system, user, role="planner", model=self.model, temperature=temperature
        )


def _feedback_block(feedback: str) -> str:
    if not feedback:
        return ""
    return f"\nFEEDBACK from the previous failed attempt (fix this):\n{feedback}\n"
