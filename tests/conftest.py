from __future__ import annotations

import pytest

from reasoning_agent import ReasoningAgent
from reasoning_agent.config import Settings
from reasoning_agent.llm.mock import MockLLM

APPLES_Q = "Alice has 3 red apples and twice as many green apples as red. How many apples does she have in total?"


def plan(answer_type: str = "count", **overrides) -> dict:
    data = {
        "restated_question": "Total apples?",
        "quantities": ["red = 3", "green = 2 x red"],
        "assumptions": [],
        "ambiguities": [],
        "answer_type": answer_type,
        "steps": ["red = 3", "green = 2 * 3", "total = red + green", "check non-negative"],
    }
    data.update(overrides)
    return data


def execution(final_value=9, final_answer="9 apples", calcs=None, explanation=None) -> dict:
    return {
        "step_results": [{"step": "total", "result": str(final_value)}],
        "calculations": calcs if calcs is not None else [
            {"description": "green", "expr": "2 * 3", "result": 6},
            {"description": "total", "expr": "3 + 6", "result": 9},
        ],
        "final_value": final_value,
        "final_answer": final_answer,
        "user_explanation": explanation or "She has 3 red and 6 green apples, so 9 in total.",
    }


def resolved(value=9, answer="9 apples") -> dict:
    return {"brief_reasoning": "3 + 2*3 = 9", "final_value": value, "final_answer": answer}


def approve() -> dict:
    return {"approved": True, "answers_the_question": True, "consistent_with_steps": True,
            "independent_answer_equivalent": True, "issues": []}


def reject(issue: str) -> dict:
    return {"approved": False, "answers_the_question": True, "consistent_with_steps": False,
            "independent_answer_equivalent": False, "issues": [issue]}


@pytest.fixture
def make_agent(tmp_path):
    def _make(script: dict, max_retries: int = 2) -> tuple[ReasoningAgent, MockLLM]:
        llm = MockLLM(script)
        settings = Settings(provider="mock", max_retries=max_retries, log_dir=tmp_path)
        return ReasoningAgent(llm=llm, settings=settings), llm

    return _make
