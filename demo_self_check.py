#!/usr/bin/env python3
"""Show the verify -> retry -> fail paths with a REAL LLM.

On the normal test set the real model usually gets everything right first time,
so the retry logic never runs in the logs. This script wraps the real client in
a *fault injector* that corrupts the executor's output in controlled ways, so
the logs show the verifier catching the problem and the agent recovering (or
failing cleanly). The planner, the independent solver and the critic are the
real model, untouched.

Scenarios
  logic_trap        first executor answer replaced by the intuitive-but-wrong
                    bat-and-ball answer ($0.10). Its arithmetic is internally
                    correct, so only the independent solver and the critic can catch it.
  arithmetic_slip   first executor answer gets a wrong claimed result in a
                    calculation (an LLM "3 + 6 = 10" style slip) -> Python recompute catches it.
  persistent_fault  every executor answer is corrupted -> agent gives up with
                    status "failed" after MAX_RETRIES.
  missing_info      no fault: a question that cannot be answered from the given
                    information (shows the agent does not invent data).

    python demo_self_check.py            # writes logs/self_check_demo.md (+ jsonl, traces)
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

from reasoning_agent import ReasoningAgent
from reasoning_agent.config import Settings
from reasoning_agent.llm.base import LLMClient, LLMResponse
from reasoning_agent.llm.factory import build_client
from reasoning_agent.structured import extract_json
from reasoning_agent.tracing import write_trace

ROOT = Path(__file__).resolve().parent


class FaultInjector(LLMClient):
    """Delegates to a real client; corrupts executor replies according to ``mode``."""

    name = "fault-injector"

    def __init__(self, inner: LLMClient, mode: str, times: int = 1) -> None:
        self.inner, self.mode, self.remaining = inner, mode, times
        self.injected: list[str] = []

    def complete(self, system, user, *, role, **kw) -> LLMResponse:
        resp = self.inner.complete(system, user, role=role, **kw)
        if role != "executor" or self.remaining <= 0:
            return resp
        try:
            data = extract_json(resp.content)
        except Exception:
            return resp
        self.remaining -= 1
        if self.mode == "logic_trap":
            data.update(
                calculations=[{"description": "ball = total - difference", "expr": "1.10 - 1.00", "result": 0.10}],
                final_value=0.10,
                final_answer="$0.10",
                user_explanation="The bat costs $1.00 more, so the ball costs $1.10 - $1.00 = $0.10.",
            )
            note = "replaced executor answer with the intuitive wrong answer $0.10"
        else:  # arithmetic slip: bump the claimed result of the last numeric calculation
            calcs = data.get("calculations") or []
            target = next((c for c in reversed(calcs) if isinstance(c.get("result"), (int, float))
                           and not isinstance(c.get("result"), bool)), None)
            if target is None:
                return resp
            wrong = target["result"] + 1
            note = f"changed claimed result of `{target['expr']}` from {target['result']} to {wrong}"
            target["result"] = wrong
            data["final_value"] = wrong
        self.injected.append(note)
        return LLMResponse(json.dumps(data), resp.model, resp.reasoning, resp.usage)


SCENARIOS = [
    ("logic_trap", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
                   "How much does the ball cost?", 1, 2),
    ("arithmetic_slip", "Alice has 3 red apples and twice as many green apples as red. "
                        "How many apples does she have in total?", 1, 2),
    ("persistent_fault", "Sam reads 12 pages every day. How many pages does he read in 2 weeks?", 99, 1),
    ("missing_info", "A train leaves at 14:30. How long is the journey?", 0, 2),
]


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    out = ROOT / "logs"
    out.mkdir(exist_ok=True)
    md = ["# Self-check demo (real LLM + fault injection)", "",
          "The planner, independent solver and critic are the real model. Only the executor's "
          "reply is corrupted, as described per scenario. See `demo_self_check.py`.", ""]
    rows = []
    for i, (mode, question, times, max_retries) in enumerate(SCENARIOS):
        if i:
            time.sleep(30)  # free-tier token budget
        settings = Settings(max_retries=max_retries)
        llm = FaultInjector(build_client(settings), mode, times)
        agent = ReasoningAgent(llm=llm, settings=settings)
        result = agent.solve_with_trace(question)
        trace = write_trace(result, out)
        resp = result.response
        per_attempt = [
            {"attempt": a.number, "failed_checks": [c.check_name for c in a.checks if not c.passed]}
            for a in result.attempts
        ]
        rows.append({"scenario": mode, "question": question, "injected": llm.injected,
                     "final_json": resp.model_dump(), "attempts": per_attempt})
        print(f"{mode:<17} status={resp.status:<7} retries={resp.metadata.retries} "
              f"attempts={per_attempt} -> {resp.answer}")
        md += [
            f"## {mode}", "",
            f"**Question:** {question}", "",
            f"**Fault injected:** {'; '.join(llm.injected) or 'none'}", "",
            "| Attempt | Failed checks |", "|---|---|",
            *[f"| {a['attempt']} | {', '.join(a['failed_checks']) or '(none, passed)'} |" for a in per_attempt],
            "",
            f"Verifier passed: **{resp.status == 'success'}** · Retried: **{resp.metadata.retries > 0}** "
            f"(retries = {resp.metadata.retries}) · Trace: `{trace.relative_to(ROOT)}`", "",
            "```json", json.dumps(resp.model_dump(), indent=2, ensure_ascii=False), "```", "",
        ]
    (out / "self_check_demo.md").write_text("\n".join(md), encoding="utf-8")
    with (out / "self_check_demo.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"Wrote {out / 'self_check_demo.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
