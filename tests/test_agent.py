"""Agent-loop tests with a scripted mock LLM (no network)."""

import json

from reasoning_agent.llm.base import LLMError
from reasoning_agent.schemas import AgentResponse

from .conftest import APPLES_Q, approve, execution, plan, reject, resolved

REQUIRED_CHECKS = {
    "calculations_recomputed", "answer_format_and_constraints", "answer_traceable_to_calculations",
    "explanation_is_concise", "independent_resolve", "llm_verifier_review",
}


def test_success_first_try(make_agent):
    agent, llm = make_agent({
        "planner": [plan()], "executor": [execution()], "resolver": [resolved()], "critic": [approve()],
    })
    out = agent.solve(APPLES_Q)
    AgentResponse.model_validate(out)  # exact output schema
    assert out["status"] == "success"
    assert out["answer"] == "9 apples"
    assert out["metadata"]["retries"] == 0
    assert {c["check_name"] for c in out["metadata"]["checks"]} == REQUIRED_CHECKS
    assert all(c["passed"] for c in out["metadata"]["checks"])
    assert len(llm.calls) == 4  # planner, executor, resolver, critic


def test_arithmetic_error_caught_by_python_then_retry_succeeds(make_agent):
    wrong = execution(final_value=10, final_answer="10 apples", calcs=[
        {"description": "green", "expr": "2 * 3", "result": 6},
        {"description": "total", "expr": "3 + 6", "result": 10},   # LLM arithmetic slip
    ])
    agent, llm = make_agent({
        "planner": [plan(), plan()],
        "executor": [wrong, execution()],
        "resolver": [resolved(), resolved()],
        "critic": [approve(), approve()],   # even if the LLM critic misses it...
    })
    result = agent.solve_with_trace(APPLES_Q)
    out = result.response
    assert out.status == "success" and out.answer == "9 apples"
    assert out.metadata.retries == 1
    first_checks = {c.check_name: c for c in result.attempts[0].checks}
    assert not first_checks["calculations_recomputed"].passed          # ...Python catches it
    assert "claimed 10" in first_checks["calculations_recomputed"].details
    # the retry receives the verifier's feedback and runs with a higher temperature
    second_exec_call = llm.calls_for("executor")[1]
    assert "claimed 10" in second_exec_call["user"]
    assert second_exec_call["temperature"] > 0


def test_disagreement_with_independent_solver_triggers_retry(make_agent):
    agent, _ = make_agent({
        "planner": [plan(answer_type="money"), plan(answer_type="money")],
        "executor": [
            execution(0.10, "$0.10", calcs=[{"expr": "1.10 - 1.00", "result": 0.10}],
                      explanation="The ball costs 10 cents."),
            execution(0.05, "$0.05", calcs=[{"expr": "(1.10 - 1.00) / 2", "result": 0.05}],
                      explanation="Ball + (ball + 1.00) = 1.10, so the ball costs $0.05."),
        ],
        "resolver": [resolved(0.05, "$0.05"), resolved(0.05, "$0.05")],
        "critic": [reject("Bat would cost $1.10 and the total $1.20."), approve()],
    })
    result = agent.solve_with_trace("bat and ball")
    assert result.response.status == "success"
    assert result.response.answer == "$0.05"
    assert result.response.metadata.retries == 1
    first = {c.check_name: c.passed for c in result.attempts[0].checks}
    assert first["independent_resolve"] is False and first["llm_verifier_review"] is False


def test_fails_after_max_retries(make_agent):
    bad = execution(0.10, "$0.10", calcs=[{"expr": "1.10 - 1.00", "result": 0.10}], explanation="10 cents.")
    agent, llm = make_agent({
        "planner": [plan(answer_type="money")] * 3,
        "executor": [bad] * 3,
        "resolver": [resolved(0.05, "$0.05")] * 3,
        "critic": [reject("wrong")] * 3,
    }, max_retries=2)
    out = agent.solve("bat and ball")
    assert out["status"] == "failed"
    assert out["metadata"]["retries"] == 2
    assert "could not be verified after 3 attempt" in out["reasoning_visible_to_user"]
    assert "$0.10" in out["reasoning_visible_to_user"]  # best unverified answer is reported
    assert len(llm.calls_for("executor")) == 3


def test_chain_of_thought_is_not_shown_to_user(make_agent):
    rambling = execution(explanation="Wait, let me think. Hmm, 3 red, so maybe 6 green... actually 9.")
    agent, _ = make_agent({
        "planner": [plan(), plan()],
        "executor": [rambling, execution()],
        "resolver": [resolved(), resolved()],
        "critic": [approve(), approve()],
    })
    result = agent.solve_with_trace(APPLES_Q)
    out = result.response
    assert out.status == "success" and out.metadata.retries == 1
    assert "wait" not in out.reasoning_visible_to_user.lower()
    # hidden reasoning from the provider is kept in the trace only
    trace = json.dumps(result.trace())
    assert "mock reasoning for executor" in trace
    assert "mock reasoning" not in json.dumps(out.model_dump())


def test_negative_duration_rejected(make_agent):
    neg = execution(-145, "-2 hours 25 minutes",
                    calcs=[{"expr": 'to_minutes("01:40") - to_minutes("23:15")', "result": -1295}],
                    explanation="01:40 minus 23:15.")
    agent, _ = make_agent({
        "planner": [plan(answer_type="duration")], "executor": [neg],
        "resolver": [resolved(145, "2 hours 25 minutes")], "critic": [approve()],
    }, max_retries=0)
    result = agent.solve_with_trace("overnight train")
    checks = {c.check_name: c for c in result.response.metadata.checks}
    assert result.response.status == "failed"
    assert not checks["answer_format_and_constraints"].passed
    assert "negative" in checks["answer_format_and_constraints"].details
    assert not checks["independent_resolve"].passed


def test_answer_text_must_match_value(make_agent):
    mismatch = execution(final_value=9, final_answer="8 apples")
    agent, _ = make_agent({
        "planner": [plan()], "executor": [mismatch], "resolver": [resolved()], "critic": [approve()],
    }, max_retries=0)
    checks = {c.check_name: c for c in agent.solve_with_trace(APPLES_Q).response.metadata.checks}
    assert not checks["answer_traceable_to_calculations"].passed


def test_assumption_is_surfaced_for_ambiguous_questions(make_agent):
    p = plan(ambiguities=["'twice as many' could refer to the total"],
             assumptions=["green = 2 x red"])
    agent, _ = make_agent({
        "planner": [p], "executor": [execution()], "resolver": [resolved()], "critic": [approve()],
    })
    out = agent.solve(APPLES_Q)
    assert "Assumption: green = 2 x red" in out["reasoning_visible_to_user"]
    assert "Assumptions: green = 2 x red" in out["metadata"]["plan"]


def test_provider_outage_fails_fast(make_agent):
    agent, llm = make_agent({"planner": [LLMError("HTTP 401: invalid api key", status=401)]})
    out = agent.solve(APPLES_Q)
    assert out["status"] == "failed"
    assert "rejected the API key" in out["reasoning_visible_to_user"]
    assert "invalid api key" not in out["reasoning_visible_to_user"]  # raw provider text hidden
    assert len(llm.calls) == 1  # no pointless retries


def test_empty_question(make_agent):
    agent, llm = make_agent({})
    out = agent.solve("   ")
    assert out["status"] == "failed" and not llm.calls
