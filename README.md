# Multi-Step Reasoning Agent with Self-Checking

A small agent that solves word problems (arithmetic, time, scheduling and logic) in
explicit phases: **plan → execute → verify → retry**. It returns only a short answer
and a short explanation to the user. The plan, check results and retry count go
into `metadata`, and the full chain-of-thought goes into the log files.

```bash
python agent.py -q "A night train departs at 23:15 and arrives at 01:40. How long is the journey?"
```
```json
{
  "answer": "2 hours 25 minutes",
  "status": "success",
  "reasoning_visible_to_user": "The trip crosses midnight: 23:15 to 01:40 is 145 minutes, i.e. 2 hours 25 minutes.",
  "metadata": {
    "plan": "1. Parse departure 23:15 and arrival 01:40 2. Compute minutes with duration(...) ... | Assumptions: ...",
    "checks": [
      {"check_name": "calculations_recomputed",          "passed": true, "details": "All 2 calculations verified in Python"},
      {"check_name": "answer_format_and_constraints",    "passed": true, "details": "final_value 145 is a valid duration"},
      {"check_name": "answer_traceable_to_calculations", "passed": true, "details": "final_value comes from the calculations and matches the answer text"},
      {"check_name": "explanation_is_concise",           "passed": true, "details": "Short explanation with no raw chain-of-thought"},
      {"check_name": "independent_resolve",              "passed": true, "details": "Independent solver agrees (2 hours 25 minutes; compared in code)"},
      {"check_name": "llm_verifier_review",              "passed": true, "details": "Approved by verifier"}
    ],
    "retries": 0
  }
}
```

---

## 1. Quick start

```bash
git clone <this repo> && cd reasoning-agent
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env          # then put your GROQ_API_KEY in .env (free: https://console.groq.com/keys)
```

| Interface | Command |
|---|---|
| **CLI (interactive)** | `python agent.py`, then type questions (`exit` or Ctrl-D to quit) |
| **CLI (one question)** | `python agent.py -q "..."`. Add `--trace` to print the path of the debug trace, `-v` for progress logs |
| **HTTP** | `uvicorn reasoning_agent.api:app --port 8000`, then `POST /solve` with `{"question": "..."}` |
| **Python** | `from reasoning_agent import solve; solve("...")`, which returns a `dict` |
| **Unit tests (offline, no key)** | `pytest` |
| **Live evaluation** | `python run_eval.py`, which writes `logs/summary.md`, `logs/run_*.jsonl` and `logs/traces/` |
| **Self-check demo** | `python demo_self_check.py`: a real LLM plus injected executor faults, showing retry and failure (writes `logs/self_check_demo.md`) |

```bash
curl -s localhost:8000/solve -H 'content-type: application/json' \
     -d '{"question": "Alice has 3 red apples and twice as many green apples as red. How many apples does she have in total?"}'
```

### Switching LLM provider
Every provider that speaks the OpenAI Chat Completions protocol works through one client
(`reasoning_agent/llm/openai_compatible.py`). Switch providers with environment variables:

| `LLM_PROVIDER` | Key variable | Default model |
|---|---|---|
| `groq` (default) | `GROQ_API_KEY` | `openai/gpt-oss-120b` (independent solver: `qwen/qwen3.8-27b`) |
| `openai` | `OPENAI_API_KEY` | `gpt-4o-mini` |
| `gemini` | `GEMINI_API_KEY` | `gemini-2.5-flash` (OpenAI-compatible endpoint) |
| `ollama` | none | `llama3.1` (local) |
| `mock` | none | Scripted replies, used by the tests |

You can override the models with `LLM_MODEL` and `RESOLVER_MODEL`, or point at any endpoint with `LLM_BASE_URL`.
For a provider with a different API, implement `LLMClient.complete()` (in `llm/base.py`).
That interface is all the agent depends on.

---

## 2. How it works

```
question
   │
   ▼
PLANNER (LLM) ──► plan JSON: restated question, quantities, assumptions,
   │                ambiguities, answer_type, 3-7 steps
   │
   ├──────────────────────────────┬──────────────────────────────────┐
   ▼                              ▼  (runs in parallel)              │
EXECUTOR (LLM)                 INDEPENDENT SOLVER (LLM, different    │
 follows the plan; writes       model; sees ONLY the question and    │
 every computation as a         the answer format, never the plan    │
 checkable expression           or the executor's work)              │
   │                              │                                  │
   ▼                              ▼                                  │
VERIFIER                                                             │
 1. Python recomputes every calculation (safe AST evaluator)         │
 2. type / format / constraint checks (no negative counts or         │
    durations, valid HH:MM, whole-number counts, list is a list)     │
 3. final value is traceable to a calculation and matches the text   │
 4. user explanation is short and free of raw chain-of-thought       │
 5. executor's value == independent solver's value (compared in code)│
 6. LLM critic reviews interpretation and consistency                │
   │                                                                 │
   ├── all pass ──► status "success"                                 │
   └── any fail ──► feedback (failed checks + critic issues) ────────┘
                    retry (max MAX_RETRIES=2, temperature 0.4),
                    then status "failed" with the reason and the best unverified answer
```

### Design decisions

* **The LLM never does unchecked arithmetic.** The executor must list every computation
  as an expression, e.g. `{"expr": "duration(\"23:15\", \"01:40\")", "result": 145}`. The
  verifier recomputes each one with `tools.safe_eval`, a whitelisted `ast` evaluator that
  has no `eval`, no names, no attribute access and no imports. A claimed result that
  differs from the recomputed one fails the solution, even if the LLM critic approved it
  (see `test_arithmetic_error_caught_by_python_then_retry_succeeds`).
* **Time helpers are built in**: `duration` (handles crossing midnight), `add_minutes`,
  `fits` (inclusive: a slot of exactly the needed length fits), `fmt_duration`, and
  12h/24h parsing. Most of the "tricky" time cases are about these edge cases.
* **Answers are typed values, not just text.** The planner picks an `answer_type`
  (`number`, `count`, `money`, `duration`, `time`, `list`, `boolean`, `text`), and both
  solvers report a canonical `final_value` (durations are always in minutes). This lets
  the re-solve comparison run in **code**: "3 h 35 min", "215 minutes" and
  "3 hours 35 minutes" all compare equal, and slot lists compare regardless of order or
  dash style. Only free-text answers fall back to the critic's judgement.
* **The independent solver is genuinely independent.** It runs on a *different model
  family* (Qwen as well as GPT-OSS) and never sees the plan or the executor's output. That
  makes correlated mistakes less likely than asking the same model "are you sure?". It
  runs in parallel with the executor, so it adds no latency.
* **Three verification layers, cheapest and most reliable first**: deterministic code
  checks, then the cross-model comparison, then the LLM critic. The brief asks for "at
  least one" verification method. This agent uses all three.
* **The chain-of-thought stays hidden.** The user sees only `final_answer` and the
  executor's separate `user_explanation` (at most 2 sentences). A deterministic check
  rejects explanations that are too long or contain thinking markers ("wait", "let me",
  "hmm", ...). The provider's hidden reasoning (gpt-oss returns it in a separate
  `reasoning` field), raw outputs and plans are written **only** to `logs/traces/*.json`.
* **Ambiguity is surfaced.** When the planner records an ambiguity, the assumption it
  chose is appended to `reasoning_visible_to_user`, e.g. `(Assumption: ...)`.
* **Failures are robust.** Every LLM output is validated with Pydantic. Broken JSON gets
  one "repair" call that includes the exact error. Rate limits (HTTP 429) are retried,
  honouring the provider's "try again in Xs" hint. An auth failure or outage fails
  **fast** (retrying would not help), and the user sees a safe message, not the raw
  provider error.
* **Retries learn from failures.** The next attempt receives the failed checks and the
  critic's issues as feedback, and runs at temperature 0.4 instead of 0, so it doesn't
  repeat the same output.

---

## 3. Project structure

```
reasoning-agent/
├── agent.py                    # CLI
├── run_eval.py                 # live evaluation → logs/
├── demo_self_check.py          # real LLM + fault injection → shows verify/retry/fail paths
├── prompts/                    # ALL prompts live here (YAML, with few-shot examples)
│   ├── planner.yaml
│   ├── executor.yaml
│   ├── resolver.yaml           # verifier part 1: independent re-solve
│   └── verifier.yaml           # verifier part 2: LLM critic
├── reasoning_agent/
│   ├── orchestrator.py         # the agent loop (plan → execute ∥ re-solve → verify → retry)
│   ├── planner.py / executor.py / verifier.py
│   ├── tools.py                # safe calculator + time helpers
│   ├── compare.py              # type-aware answer comparison
│   ├── schemas.py              # Pydantic models (LLM outputs + final response)
│   ├── structured.py           # LLM call → JSON → validated model (with repair)
│   ├── prompts.py              # prompt loader ($placeholders via string.Template)
│   ├── config.py               # env-var settings, provider presets
│   ├── tracing.py              # writes logs/traces/*.json
│   ├── api.py                  # FastAPI POST /solve
│   └── llm/                    # base.py (interface), openai_compatible.py, mock.py, factory.py
├── tests/
│   ├── test_cases.yaml         # 10 easy + 8 tricky evaluation questions with expected answers
│   ├── test_agent.py           # agent loop: success, retry, failure, CoT hiding, ... (mock LLM)
│   ├── test_tools.py / test_compare.py / test_structured.py / test_llm_client.py / test_api.py
└── logs/                       # example run logs (committed)
```

---

## 4. Prompt documentation

The prompts are in `prompts/*.yaml`. Each file has a `system` and a `user` template.
Placeholders use `$name` (Python `string.Template`), so the JSON examples inside the
prompts need no brace escaping. The calculator documentation (`$tools`) is generated
from `tools.py`, so the prompts and the real tool set can't drift apart.

| Prompt | Output format | Examples |
|---|---|---|
| `planner.yaml` | JSON `{restated_question, quantities, assumptions, ambiguities, answer_type, steps}` | train duration, apples, meeting slots |
| `executor.yaml` | JSON `{step_results, calculations[{expr,result}], final_value, final_answer, user_explanation}` | same three, fully worked |
| `resolver.yaml` | JSON `{brief_reasoning, final_value, final_answer}` | minutes between times, marbles, leap year |
| `verifier.yaml` | JSON `{approved, answers_the_question, consistent_with_steps, independent_answer_equivalent, issues}` | one approval, two rejections (midnight crossing, a slot that's too short) |

### Why the prompts are designed this way
* **The planner is told not to solve.** If the planner computes the answer, the executor
  tends to copy it and the phases collapse into one. The planner instead names *which tool
  to use* in each step and must end with an explicit constraint-check step. It also has a
  list of common traps (midnight, inclusive boundaries, fence posts, "more than" relations).
* **The executor's output is shaped to be verifiable.** Requiring
  `calculations[].expr` in a restricted language, with "no variable names, literals only",
  turns the LLM's arithmetic into something code can check. The prompt states plainly that
  mismatches are rejected, so the model has a reason to write expressions that really
  produce its claimed results.
* **Canonical `final_value` with the format in the request.** Each request states the
  canonical format for that answer type (e.g. *"duration: total minutes"*), so the two
  solvers produce comparable values without any string parsing.
* **The resolver gets the minimum context**: only the question and the answer format. It
  gets different few-shot examples from the executor, so it doesn't copy a pattern.
* **The critic receives the Python recomputation results** next to the solution. It
  judges interpretation, not arithmetic, and has been told not to reject trivial wording.
* **Every prompt is JSON-only** and is used with the provider's JSON mode. All outputs are
  validated against Pydantic schemas in `schemas.py`.

### What didn't work well (and what I changed)
<!-- filled from the live runs -->
* **Internal labels leaked into the user explanation.** In an early run the meeting-slot
  answer said *"Slot C is exactly 60 minutes long…"*, but the user never saw "Slot C"; it
  came from the plan. I added an executor rule: *"Refer to things the way the QUESTION
  does, never by internal labels from the plan."*
* **The free-tier rate limit (8k tokens/min on gpt-oss-120b) caused failed answers.**
  One question uses about 5.5k tokens across 4 calls, and generic exponential backoff
  gave up too early. The client now reads Groq's *"Please try again in 8.57s"* hint and
  `Retry-After`, and `run_eval.py` pauses between questions.
* **A daily token quota looked like a hang.** After several full runs the free tier's
  200k tokens/day limit on `gpt-oss-120b` ran out, and Groq began answering *"try again
  in 6m23s"*. The retry loop kept sleeping, so a question sat for over 10 minutes with no
  output. Now, when the provider asks for a wait longer than `max_wait` (65 s), the client
  fails fast with a clear "rate limit" status. `run_eval.py` stops instead of logging fake
  failures, and `--resume` continues the same run later.
* **Raw provider errors reached the user.** The first rate-limit failure put the full
  Groq error message, including the organisation id, into `reasoning_visible_to_user`.
  Errors now carry a safe `public_message`, and the raw text goes only to the trace.
* **I didn't trust LLM-only verification.** A critic that's only asked "is this right?"
  tends to approve fluent but wrong work, because it reads the solution's own reasoning
  and agrees with it. That is why arithmetic is checked in code and the cross-check uses a
  different model that never sees the solution.

### What I would improve with more time
* **Majority voting / self-consistency** when the executor and the independent solver
  disagree: run a third solver instead of retrying blindly.
* **A tool-calling executor** (native function calling) instead of expressions inside
  JSON, plus more tools (dates and calendars, unit conversion, percentages).
* **Calibrated difficulty routing**: skip the critic for trivially verified arithmetic,
  saving about 25% of tokens, and escalate to a stronger model only on retries.
* **A larger, adversarial test set** (date arithmetic, time zones, ambiguous plurals), with
  the eval run in CI against a pinned model, and tracking of accuracy and cost per release.
* **Streaming progress** to the HTTP client (planning… verifying…) and request-level caching.

---

## 5. Evaluation

`tests/test_cases.yaml` contains **10 easy** and **8 tricky** questions. Each has an
expected value and, for the tricky ones, a note on the trap. `python run_eval.py` runs
them and logs, for each question, **the question, the final JSON, whether the verifier
passed, whether the agent retried**, plus correctness against the expected value and the
latency.

<!-- RESULTS -->

Full outputs: [`logs/summary.md`](logs/summary.md) (table + every final JSON),
`logs/run_*.jsonl` (machine-readable), and `logs/traces/` (full per-question traces:
plans, raw LLM outputs, hidden reasoning, every check).

### Unit tests (offline)
`pytest` runs 78 tests in under a second using the scripted `MockLLM`. They cover the
success path, **an arithmetic slip caught by Python although the LLM critic approved it**,
retry after disagreement with the independent solver, failure after max retries, hiding of
chain-of-thought, rejection of negative durations, answer text vs value mismatch, surfacing
of assumptions, fail-fast on auth errors, JSON repair, safe-evaluator security
(`__import__`, attribute access, huge exponents), time edge cases, and the HTTP endpoint.

---

## 6. Assumptions and limitations
* Clock times are on the same day unless the end is earlier than the start, in which
  case the interval is assumed to cross midnight once (the duration is less than 24 h).
* "Fits in a slot" is inclusive: a slot of exactly the required length fits. A meeting
  can't be split across slots.
* Money is in the currency's main unit (`0.05` = 5 cents). Durations are compared in minutes.
* The calculator covers arithmetic and clock times. Date arithmetic (e.g. days between
  calendar dates) is done by the LLM and checked by the independent solver and the critic,
  but not recomputed in code.
* Each question costs 4 LLM calls (about 5–6k tokens) when it passes first time, and
  4 more per retry.
