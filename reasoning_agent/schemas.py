"""Pydantic models for every LLM output and for the final agent response.

Every LLM call is validated against one of these models, so malformed output is
caught at the boundary (and repaired / retried) instead of crashing later.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

AnswerType = Literal["number", "count", "money", "duration", "time", "list", "boolean", "text"]

ANSWER_TYPE_FORMATS = {
    "number": "a JSON number",
    "count": "a JSON integer (how many of something)",
    "money": "a JSON number in the currency's main unit (e.g. 0.05 for 5 cents)",
    "duration": "a JSON number: the TOTAL length in minutes (e.g. 215 for 3 h 35 min)",
    "time": 'a clock time string "HH:MM" in 24-hour format',
    "list": "a JSON array of short strings (e.g. time slots as \"11:00-12:00\")",
    "boolean": "true or false",
    "text": "a short string",
}


# --------------------------------------------------------------------------- #
# Planner
# --------------------------------------------------------------------------- #
class Plan(BaseModel):
    restated_question: str = Field(description="What exactly is being asked, in one sentence")
    quantities: list[str] = Field(default_factory=list, description="Given facts / numbers / times")
    assumptions: list[str] = Field(default_factory=list)
    ambiguities: list[str] = Field(default_factory=list)
    answer_type: AnswerType
    steps: list[str] = Field(min_length=1)

    @field_validator("answer_type", mode="before")
    @classmethod
    def _lower(cls, v: Any) -> Any:
        return v.strip().lower() if isinstance(v, str) else v

    def as_text(self) -> str:
        return " ".join(f"{i}. {s}" for i, s in enumerate(self.steps, 1))


# --------------------------------------------------------------------------- #
# Executor
# --------------------------------------------------------------------------- #
class Calculation(BaseModel):
    description: str = ""
    expr: str
    result: Any


class StepResult(BaseModel):
    step: str
    result: str


class Execution(BaseModel):
    step_results: list[StepResult] = Field(default_factory=list)
    calculations: list[Calculation] = Field(default_factory=list)
    final_value: Any = None
    final_answer: str
    user_explanation: str

    @field_validator("step_results", mode="before")
    @classmethod
    def _coerce_steps(cls, v: Any) -> Any:
        # tolerate ["text", ...] instead of [{"step":..,"result":..}]
        if isinstance(v, list):
            return [
                {"step": str(i + 1), "result": s} if isinstance(s, str) else
                {**s, "result": str(s.get("result", ""))} if isinstance(s, dict) else s
                for i, s in enumerate(v)
            ]
        return v


# --------------------------------------------------------------------------- #
# Independent solver (verifier, part 1)
# --------------------------------------------------------------------------- #
class IndependentSolution(BaseModel):
    brief_reasoning: str = ""
    final_value: Any = None
    final_answer: str


# --------------------------------------------------------------------------- #
# Critic (verifier, part 2)
# --------------------------------------------------------------------------- #
class Critique(BaseModel):
    approved: bool
    answers_the_question: bool = True
    consistent_with_steps: bool = True
    independent_answer_equivalent: bool | None = None
    issues: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Final response (exact schema from the assignment)
# --------------------------------------------------------------------------- #
class Check(BaseModel):
    check_name: str
    passed: bool
    details: str


class Metadata(BaseModel):
    plan: str
    checks: list[Check]
    retries: int


class AgentResponse(BaseModel):
    answer: str
    status: Literal["success", "failed"]
    reasoning_visible_to_user: str
    metadata: Metadata
