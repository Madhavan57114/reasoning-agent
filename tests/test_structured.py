import pytest

from reasoning_agent.llm.mock import MockLLM
from reasoning_agent.schemas import Plan
from reasoning_agent.structured import StructuredOutputError, call_structured, extract_json

from .conftest import plan


def test_extract_json_handles_fences_prose_and_think_blocks():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Sure! Here it is: {"a": 1} hope that helps') == {"a": 1}
    assert extract_json('<think>hmm {"no": 0}</think>{"a": 1}') == {"a": 1}


def test_repair_call_after_invalid_output():
    llm = MockLLM({"planner": ["this is not json", plan()]})
    result, record = call_structured(llm, Plan, "sys", "user", role="planner")
    assert result.answer_type == "count"
    assert record.repaired is True
    # the second call must include the error so the model can fix it
    assert "could not be used" in llm.calls_for("planner")[1]["user"]


def test_schema_violation_is_repaired():
    bad = plan()
    del bad["steps"]
    llm = MockLLM({"planner": [bad, plan()]})
    result, _ = call_structured(llm, Plan, "sys", "user", role="planner")
    assert result.steps


def test_gives_up_after_one_repair():
    llm = MockLLM({"planner": ["nope", "still nope"]})
    with pytest.raises(StructuredOutputError):
        call_structured(llm, Plan, "sys", "user", role="planner")
