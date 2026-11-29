"""The agent loop: plan -> execute (+ independent re-solve in parallel) -> verify -> retry."""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .config import Settings
from .executor import Executor
from .llm.base import LLMClient, LLMError
from .llm.factory import build_client
from .planner import Planner
from .schemas import AgentResponse, Check, Execution, IndependentSolution, Metadata, Plan
from .structured import StructuredOutputError
from .verifier import Verification, Verifier

log = logging.getLogger(__name__)


@dataclass
class Attempt:
    number: int
    temperature: float
    feedback_in: str = ""
    plan: Plan | None = None
    execution: Execution | None = None
    independent: IndependentSolution | None = None
    verification: Verification | None = None
    error: str | None = None          # full error, trace only
    public_error: str | None = None   # safe summary for the response
    provider_error: bool = False      # the LLM provider failed (quota/auth/outage)
    calls: list[dict] = field(default_factory=list)

    @property
    def checks(self) -> list[Check]:
        if self.verification:
            return self.verification.checks
        return [Check(check_name="pipeline", passed=False,
                      details=self.public_error or "attempt did not complete")]

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.number,
            "temperature": self.temperature,
            "feedback_in": self.feedback_in,
            "plan": self.plan.model_dump() if self.plan else None,
            "execution": self.execution.model_dump() if self.execution else None,
            "independent_solution": self.independent.model_dump() if self.independent else None,
            "critique": self.verification.critique.model_dump()
            if self.verification and self.verification.critique else None,
            "checks": [c.model_dump() for c in self.checks],
            "error": self.error,
            "llm_calls": self.calls,
        }


@dataclass
class SolveResult:
    response: AgentResponse
    attempts: list[Attempt]
    elapsed_s: float
    question: str
    models: dict[str, str | None]

    @property
    def final_value(self) -> Any:
        last = self.attempts[-1] if self.attempts else None
        return last.execution.final_value if last and last.execution else None

    @property
    def answer_type(self) -> str | None:
        last = self.attempts[-1] if self.attempts else None
        return last.plan.answer_type if last and last.plan else None

    @property
    def provider_failed(self) -> bool:
        return any(a.provider_error for a in self.attempts)

    @property
    def verifier_passed(self) -> bool:
        return self.response.status == "success"

    def trace(self) -> dict[str, Any]:
        """Full debugging trace (includes hidden reasoning) - for logs only."""
        return {
            "question": self.question,
            "models": self.models,
            "elapsed_s": round(self.elapsed_s, 2),
            "response": self.response.model_dump(),
            "attempts": [a.to_dict() for a in self.attempts],
        }


class ReasoningAgent:
    def __init__(self, llm: LLMClient | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.llm = llm or build_client(self.settings)
        s = self.settings
        self.planner = Planner(self.llm, s.model)
        self.executor = Executor(self.llm, s.model)
        self.verifier = Verifier(self.llm, s.model, s.resolver_model)
        self._pool = ThreadPoolExecutor(max_workers=2)

    # ------------------------------------------------------------------ #
    def solve(self, question: str) -> dict:
        """Solve a question and return the JSON-serialisable response dict."""
        return self.solve_with_trace(question).response.model_dump()

    def solve_with_trace(self, question: str) -> SolveResult:
        question = (question or "").strip()
        started = time.perf_counter()
        attempts: list[Attempt] = []
        feedback = ""
        fatal: str | None = None

        if not question:
            fatal = "The question is empty."
        else:
            for n in range(self.settings.max_retries + 1):
                temperature = 0.0 if n == 0 else self.settings.retry_temperature
                attempt = Attempt(number=n, temperature=temperature, feedback_in=feedback)
                attempts.append(attempt)
                try:
                    self._run_attempt(question, attempt)
                except StructuredOutputError as exc:  # model kept returning bad JSON - retry
                    attempt.error = str(exc)
                    attempt.public_error = "the model returned output that did not match the required JSON schema"
                    feedback = f"- The previous attempt produced invalid output: {exc}"
                    log.warning("attempt %d: %s", n, exc)
                    continue
                except LLMError as exc:  # provider down / auth error - retrying will not help
                    attempt.error = str(exc)
                    attempt.public_error = exc.public_message
                    attempt.provider_error = True
                    fatal = f"The answer could not be computed because {exc.public_message}."
                    log.error("attempt %d: %s", n, exc)
                    break
                if attempt.verification and attempt.verification.passed:
                    break
                feedback = attempt.verification.feedback() if attempt.verification else ""
                log.info("attempt %d failed verification:\n%s", n, feedback)

        response = self._build_response(attempts, fatal)
        return SolveResult(
            response=response,
            attempts=attempts,
            elapsed_s=time.perf_counter() - started,
            question=question,
            models={"main": self.settings.model, "resolver": self.settings.resolver_model,
                    "provider": self.settings.provider},
        )

    # ------------------------------------------------------------------ #
    def _run_attempt(self, question: str, attempt: Attempt) -> None:
        t, fb = attempt.temperature, attempt.feedback_in

        plan, rec = self.planner.plan(question, fb, t)
        attempt.plan = plan
        attempt.calls.append(rec.to_dict())

        # The independent solver only needs the question and the answer type, so
        # it runs concurrently with the executor.
        resolver_future = self._pool.submit(self.verifier.independent_solve, question, plan, t)
        try:
            execution, rec = self.executor.execute(question, plan, fb, t)
            attempt.execution = execution
            attempt.calls.append(rec.to_dict())
        finally:
            try:
                independent, rec_r = resolver_future.result()
                attempt.independent = independent
                attempt.calls.append(rec_r.to_dict())
            except (StructuredOutputError, LLMError) as exc:
                log.warning("independent solver failed: %s", exc)

        verification = self.verifier.verify(question, plan, execution, attempt.independent, t)
        attempt.verification = verification
        attempt.calls.extend(r.to_dict() for r in verification.records)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_response(attempts: list[Attempt], fatal: str | None) -> AgentResponse:
        last = attempts[-1] if attempts else None
        plan_text = ""
        if last and last.plan:
            plan_text = last.plan.as_text()
            if last.plan.assumptions:
                plan_text += " | Assumptions: " + "; ".join(last.plan.assumptions)
        checks = last.checks if last else [Check(check_name="input", passed=False, details=fatal or "")]
        retries = max(len(attempts) - 1, 0)

        if last and last.verification and last.verification.passed and last.execution:
            explanation = last.execution.user_explanation.strip()
            if last.plan and last.plan.ambiguities and last.plan.assumptions:
                note = last.plan.assumptions[0]
                if note.lower() not in explanation.lower():
                    explanation += f" (Assumption: {note})"
            return AgentResponse(
                answer=last.execution.final_answer,
                status="success",
                reasoning_visible_to_user=explanation,
                metadata=Metadata(plan=plan_text, checks=checks, retries=retries),
            )

        # ---- failed ----
        if fatal:
            reason = fatal
        else:
            failed = [c for c in checks if not c.passed]
            reason = failed[0].details if failed else "verification did not pass"
            reason = f"The answer could not be verified after {len(attempts)} attempt(s): {reason.rstrip('. ')}."
        candidate = last.execution.final_answer if last and last.execution else None
        if candidate and not fatal:
            reason = reason.rstrip(". ") + f". Best unverified answer: {candidate}."
        return AgentResponse(
            answer="Unable to produce a verified answer.",
            status="failed",
            reasoning_visible_to_user=reason[:600],
            metadata=Metadata(plan=plan_text or "(no plan)", checks=checks, retries=retries),
        )
