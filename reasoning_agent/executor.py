"""Phase 2 - Executor: follows the plan and produces a checkable solution."""

from __future__ import annotations

from .llm.base import LLMClient
from .planner import _feedback_block
from .prompts import load_prompt
from .schemas import ANSWER_TYPE_FORMATS, Execution, Plan
from .structured import CallRecord, call_structured


class Executor:
    def __init__(self, llm: LLMClient, model: str | None = None) -> None:
        self.llm = llm
        self.model = model
        self.prompt = load_prompt("executor")

    def execute(
        self, question: str, plan: Plan, feedback: str = "", temperature: float = 0.0
    ) -> tuple[Execution, CallRecord]:
        system, user = self.prompt.render(
            question=question,
            plan=plan.model_dump_json(indent=2),
            answer_type=plan.answer_type,
            answer_format=ANSWER_TYPE_FORMATS[plan.answer_type],
            feedback=_feedback_block(feedback),
        )
        return call_structured(
            self.llm, Execution, system, user, role="executor", model=self.model, temperature=temperature
        )
