#!/usr/bin/env python3
"""Run the agent on tests/test_cases.yaml and write logs.

Outputs (in logs/ by default):
  run_<timestamp>.jsonl   one line per question: question, final JSON, verifier result,
                          retries, expected value, correctness, timing
  summary.md              results table + every final JSON (human readable)
  traces/*.json           full debug trace per question (plans, raw outputs, hidden reasoning)

    python run_eval.py                    # all cases
    python run_eval.py --only T01 T02     # cases whose id starts with these prefixes
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from reasoning_agent import ReasoningAgent
from reasoning_agent.compare import values_match
from reasoning_agent.tracing import write_trace

ROOT = Path(__file__).resolve().parent


def load_cases(path: Path) -> list[dict]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = []
    for category, items in data.items():
        for item in items:
            cases.append({**item, "category": category})
    return cases


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=ROOT / "tests" / "test_cases.yaml")
    parser.add_argument("--out", type=Path, default=ROOT / "logs")
    parser.add_argument("--only", nargs="*", help="run only case ids starting with these prefixes")
    parser.add_argument("--pause", type=float, default=30.0,
                        help="seconds between questions (helps with free-tier rate limits)")
    parser.add_argument("--resume", action="store_true",
                        help="continue the latest run_*.jsonl, skipping cases it already has")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    cases = load_cases(args.cases)
    if args.only:
        cases = [c for c in cases if any(c["id"].startswith(p) for p in args.only)]

    agent = ReasoningAgent()
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    previous = sorted(args.out.glob("run_*.jsonl"))
    if args.resume and previous:
        jsonl_path = previous[-1]
        stamp = jsonl_path.stem.removeprefix("run_")
        rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        done = {r["id"] for r in rows}
        order = {c["id"]: i for i, c in enumerate(cases)}
        cases = [c for c in cases if c["id"] not in done]
        print(f"Resuming {jsonl_path.name}: {len(done)} done, {len(cases)} to go")
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        jsonl_path = args.out / f"run_{stamp}.jsonl"
        order = {c["id"]: i for i, c in enumerate(cases)}
    aborted = None

    with jsonl_path.open("a", encoding="utf-8") as fh:
        for i, case in enumerate(cases, 1):
            if i > 1 and args.pause:
                time.sleep(args.pause)
            result = agent.solve_with_trace(case["question"])
            if result.provider_failed:
                # quota / auth / outage: not an agent result - stop without logging it
                aborted = result.response.reasoning_visible_to_user
                print(f"Stopping: {aborted} Re-run with --resume later.")
                break
            trace_path = write_trace(result, args.out)
            expected = case["expected"]
            correct = (
                result.response.status == "success"
                and bool(values_match(result.final_value, expected["value"], expected["type"]))
            )
            row = {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "final_json": result.response.model_dump(),
                "verifier_passed": result.verifier_passed,
                "retried": result.response.metadata.retries > 0,
                "retries": result.response.metadata.retries,
                "final_value": result.final_value,
                "expected": expected,
                "correct": correct,
                "elapsed_s": round(result.elapsed_s, 2),
                "trace_file": str(trace_path.relative_to(args.out.parent)) if trace_path.is_relative_to(args.out.parent) else str(trace_path),
            }
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
            fh.flush()
            rows.append(row)
            mark = "OK " if correct else "BAD"
            print(f"[{i:2}/{len(cases)}] {mark} {case['id']:<28} status={result.response.status:<7} "
                  f"retries={row['retries']} {row['elapsed_s']:>5.1f}s  -> {result.response.answer}")

    rows.sort(key=lambda r: order.get(r["id"], 1_000))
    summary = render_summary(rows, agent, stamp)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    n_ok = sum(r["correct"] for r in rows)
    print(f"\nCorrect: {n_ok}/{len(rows)}   verifier passed: {sum(r['verifier_passed'] for r in rows)}/{len(rows)}"
          f"   retried: {sum(r['retried'] for r in rows)}")
    print(f"Wrote {jsonl_path} and {args.out / 'summary.md'}")
    if aborted:
        return 3
    return 0 if n_ok == len(rows) else 1


def render_summary(rows: list[dict], agent: ReasoningAgent, stamp: str) -> str:
    s = agent.settings
    lines = [
        "# Evaluation run",
        "",
        f"- Run: `{stamp}`",
        f"- Provider: `{s.provider}` | main model: `{s.model}` | independent solver: `{s.resolver_model}`",
        f"- Max retries: {s.max_retries}",
        "",
    ]
    for cat in ("easy", "tricky"):
        sub = [r for r in rows if r["category"] == cat]
        if sub:
            lines.append(
                f"- **{cat}**: {sum(r['correct'] for r in sub)}/{len(sub)} correct, "
                f"{sum(r['verifier_passed'] for r in sub)}/{len(sub)} verifier passed, "
                f"{sum(r['retried'] for r in sub)} retried"
            )
    lines += [
        "",
        "| ID | Question | Answer | Expected | Correct | Verifier passed | Retries | Time (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        q = r["question"].replace("|", "\\|")
        lines.append(
            f"| {r['id']} | {q} | {r['final_json']['answer']} | {r['expected']['value']} | "
            f"{'yes' if r['correct'] else 'NO'} | {'yes' if r['verifier_passed'] else 'NO'} | "
            f"{r['retries']} | {r['elapsed_s']} |"
        )
    lines += ["", "## Final JSON per question", ""]
    for r in rows:
        lines += [
            f"### {r['id']}",
            "",
            f"**Question:** {r['question']}",
            "",
            f"Verifier passed: **{r['verifier_passed']}** · Retried: **{r['retried']}** "
            f"(retries = {r['retries']}) · Trace: `{r['trace_file']}`",
            "",
            "```json",
            json.dumps(r["final_json"], indent=2, ensure_ascii=False),
            "```",
            "",
        ]
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
