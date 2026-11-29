"""Phase 3 - Verifier.

Three independent layers, cheapest and most reliable first:

1. Deterministic checks in Python (no LLM):
   - every calculation is recomputed with the safe evaluator,
   - the final value has the right type/format and satisfies basic constraints,
   - the final value is traceable to a calculation and matches the answer text,
   - the user-facing explanation is short and contains no raw chain-of-thought.
2. Independent re-solve: a separate LLM call (by default a different model) that
   sees only the question; its canonical value is compared in code.
3. LLM critic: reviews the whole solution for consistency and interpretation.

The solution is accepted only if every check passes.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .compare import NUMERIC_TYPES, numbers_close, results_match, to_number, values_match
from .llm.base import LLMClient
from .prompts import load_prompt
from .schemas import ANSWER_TYPE_FORMATS, Check, Critique, Execution, IndependentSolution, Plan
from .structured import CallRecord, call_structured
from .tools import ToolError, safe_eval, to_minutes

COT_MARKERS = re.compile(
    r"\b(wait|hmm+|let me|let's re|actually,|i think|on second thought|scratch that|oops)\b",
    re.IGNORECASE,
)
MAX_EXPLANATION_CHARS = 400
MAX_EXPLANATION_SENTENCES = 3


@dataclass
class Verification:
    checks: list[Check]
    critique: Critique | None = None
    records: list[CallRecord] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def feedback(self) -> str:
        lines = [f"- {c.check_name}: {c.details}" for c in self.checks if not c.passed]
        if self.critique and self.critique.issues:
            lines += [f"- verifier issue: {i}" for i in self.critique.issues]
        return "\n".join(dict.fromkeys(lines))  # de-duplicate, keep order


class Verifier:
    def __init__(self, llm: LLMClient, model: str | None = None, resolver_model: str | None = None) -> None:
        self.llm = llm
        self.model = model
        self.resolver_model = resolver_model
        self.resolver_prompt = load_prompt("resolver")
        self.critic_prompt = load_prompt("verifier")

    # ------------------------------------------------------------------ #
    # Layer 2: independent re-solve (can run in parallel with the executor)
    # ------------------------------------------------------------------ #
    def independent_solve(
        self, question: str, plan: Plan, temperature: float = 0.0
    ) -> tuple[IndependentSolution, CallRecord]:
        system, user = self.resolver_prompt.render(
            question=question,
            answer_type=plan.answer_type,
            answer_format=ANSWER_TYPE_FORMATS[plan.answer_type],
        )
        return call_structured(
            self.llm, IndependentSolution, system, user,
            role="resolver", model=self.resolver_model, temperature=temperature,
        )

    # ------------------------------------------------------------------ #
    # Full verification
    # ------------------------------------------------------------------ #
    def verify(
        self,
        question: str,
        plan: Plan,
        execution: Execution,
        independent: IndependentSolution | None,
        temperature: float = 0.0,
    ) -> Verification:
        checks: list[Check] = []
        recompute_lines: list[str] = []

        # 1a. recompute every calculation
        checks.append(self._check_calculations(plan, execution, recompute_lines))
        # 1b. type / format / constraints
        checks.append(self._check_value(plan, execution))
        # 1c. final value traceable to calculations and consistent with answer text
        trace_check = self._check_traceable(plan, execution)
        if trace_check:
            checks.append(trace_check)
        # 1d. explanation is short and has no chain-of-thought
        checks.append(self._check_explanation(execution))

        # 3. LLM critic (also judges equivalence for free-text answers)
        system, user = self.critic_prompt.render(
            question=question,
            assumptions="; ".join(plan.assumptions) or "none",
            answer_type=plan.answer_type,
            solution=execution.model_dump_json(indent=2),
            recomputation="\n".join(recompute_lines) or "(no calculations)",
            independent_answer=(
                json.dumps({"final_value": independent.final_value, "final_answer": independent.final_answer})
                if independent else "(not available)"
            ),
        )
        critique, record = call_structured(
            self.llm, Critique, system, user, role="critic", model=self.model, temperature=temperature
        )

        # 2. compare with the independent solution
        checks.append(self._check_independent(plan, execution, independent, critique))
        checks.append(
            Check(
                check_name="llm_verifier_review",
                passed=critique.approved,
                details="Approved by verifier" if critique.approved
                else "; ".join(critique.issues) or "Verifier rejected the solution without details",
            )
        )
        return Verification(checks=checks, critique=critique, records=[record])

    # ------------------------------------------------------------------ #
    # individual deterministic checks
    # ------------------------------------------------------------------ #
    @staticmethod
    def _check_calculations(plan: Plan, execution: Execution, lines: list[str]) -> Check:
        calcs = execution.calculations
        if not calcs:
            needs_calc = plan.answer_type in NUMERIC_TYPES or plan.answer_type == "time"
            return Check(
                check_name="calculations_recomputed",
                passed=not needs_calc,
                details="No calculations were listed for a numeric answer; every computation must be "
                "written as a checkable expression" if needs_calc else "No calculations needed",
            )
        problems = []
        for c in calcs:
            try:
                actual = safe_eval(c.expr)
            except ToolError as exc:
                problems.append(f"`{c.expr}` could not be evaluated ({exc})")
                lines.append(f"{c.expr} -> ERROR: {exc}")
                continue
            ok = results_match(c.result, actual)
            lines.append(f"{c.expr} -> {actual!r} (claimed {c.result!r}) {'OK' if ok else 'MISMATCH'}")
            if not ok:
                problems.append(f"`{c.expr}` = {actual!r}, but the solution claimed {c.result!r}")
        return Check(
            check_name="calculations_recomputed",
            passed=not problems,
            details=f"All {len(calcs)} calculations verified in Python" if not problems else "; ".join(problems),
        )

    @staticmethod
    def _check_value(plan: Plan, execution: Execution) -> Check:
        t, v = plan.answer_type, execution.final_value
        problem = None
        if v is None or v == "":
            problem = "final_value is missing"
        elif t in NUMERIC_TYPES:
            n = to_number(v)
            if n is None:
                problem = f"final_value {v!r} is not a number"
            elif t in ("count", "duration") and n < 0:
                problem = f"{t} cannot be negative (got {n:g})"
            elif t == "count" and not float(n).is_integer():
                problem = f"a count must be a whole number (got {n:g})"
        elif t == "time":
            try:
                to_minutes(str(v))
            except ToolError as exc:
                problem = str(exc)
        elif t == "list" and not isinstance(v, list):
            problem = f"final_value should be a list, got {type(v).__name__}"
        elif t == "boolean" and not isinstance(v, bool):
            problem = f"final_value should be true/false, got {v!r}"
        return Check(
            check_name="answer_format_and_constraints",
            passed=problem is None,
            details=problem or f"final_value {v!r} is a valid {t}",
        )

    @staticmethod
    def _check_traceable(plan: Plan, execution: Execution) -> Check | None:
        """For numeric answers: the value must come from a calculation and agree
        with the number(s) shown in the user-facing answer."""
        if plan.answer_type not in NUMERIC_TYPES or not execution.calculations:
            return None
        value = to_number(execution.final_value)
        if value is None:
            return None
        problems = []
        results = []
        for c in execution.calculations:
            try:
                results.append(safe_eval(c.expr))
            except ToolError:
                pass
        numeric_results = [float(r) for r in results if isinstance(r, (int, float)) and not isinstance(r, bool)]
        if numeric_results and not any(numbers_close(value, r) for r in numeric_results):
            problems.append(f"final_value {value:g} does not equal the result of any calculation")

        text_value = _number_in_text(execution.final_answer, plan.answer_type)
        if text_value is not None and not numbers_close(text_value, value):
            problems.append(
                f"final_answer '{execution.final_answer}' does not match final_value {value:g}"
            )
        return Check(
            check_name="answer_traceable_to_calculations",
            passed=not problems,
            details="; ".join(problems) or "final_value comes from the calculations and matches the answer text",
        )

    @staticmethod
    def _check_explanation(execution: Execution) -> Check:
        text = execution.user_explanation.strip()
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text) if s]
        problems = []
        if not text:
            problems.append("user_explanation is empty")
        if len(text) > MAX_EXPLANATION_CHARS or len(sentences) > MAX_EXPLANATION_SENTENCES:
            problems.append(f"user_explanation is too long ({len(sentences)} sentences, {len(text)} chars)")
        marker = COT_MARKERS.search(text)
        if marker:
            problems.append(f"user_explanation contains raw thinking ('{marker.group(0)}')")
        return Check(
            check_name="explanation_is_concise",
            passed=not problems,
            details="; ".join(problems) or "Short explanation with no raw chain-of-thought",
        )

    @staticmethod
    def _check_independent(
        plan: Plan, execution: Execution, independent: IndependentSolution | None, critique: Critique
    ) -> Check:
        if independent is None:
            return Check(check_name="independent_resolve", passed=False,
                         details="Independent solver produced no answer")
        match = values_match(execution.final_value, independent.final_value, plan.answer_type)
        how = "compared in code"
        if match is None:  # free text / unparseable -> rely on the critic's judgement
            match = bool(critique.independent_answer_equivalent)
            how = "judged by verifier"
        return Check(
            check_name="independent_resolve",
            passed=match,
            details=(
                f"Independent solver agrees ({independent.final_answer}; {how})" if match else
                f"Independent solver got {independent.final_answer!r} (value {independent.final_value!r}) "
                f"but the solution says {execution.final_answer!r} (value {execution.final_value!r}); {how}"
            ),
        )


_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)\s*(h|hr|hrs|hours?|m|min|mins|minutes?)\b", re.IGNORECASE)


def _number_in_text(text: str, answer_type: str) -> float | None:
    """Extract the number a user-facing answer states (durations in minutes).
    Returns None when the text has no single clear number."""
    if answer_type == "duration":
        parts = _DURATION_PART.findall(text)
        if not parts:
            return None
        return sum(float(n) * (60 if u.lower().startswith("h") else 1) for n, u in parts)
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if len(nums) != 1:
        return None
    number = float(nums[0].replace(",", ""))
    if answer_type == "money" and re.search(r"\d\s*(cents?|¢)", text, re.IGNORECASE):
        number /= 100
    return number
