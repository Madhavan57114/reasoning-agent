#!/usr/bin/env python3
"""Command-line interface.

    python agent.py                      # interactive: type questions, Ctrl-D to quit
    python agent.py -q "question"        # one question, prints the JSON
    python agent.py -q "..." --trace     # also print where the full trace was written
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from reasoning_agent import ReasoningAgent
from reasoning_agent.llm.base import LLMError
from reasoning_agent.tracing import write_trace


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-step reasoning agent with self-checking")
    parser.add_argument("-q", "--question", help="question to solve (omit for interactive mode)")
    parser.add_argument("--trace", action="store_true", help="print the path of the full debug trace")
    parser.add_argument("--no-log", action="store_true", help="do not write a trace file")
    parser.add_argument("-v", "--verbose", action="store_true", help="show agent progress logs")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    if not args.verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        agent = ReasoningAgent()
    except LLMError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    def run(question: str) -> None:
        result = agent.solve_with_trace(question)
        print(json.dumps(result.response.model_dump(), indent=2, ensure_ascii=False))
        if not args.no_log:
            path = write_trace(result, agent.settings.log_dir)
            if args.trace:
                print(f"[trace: {path}]", file=sys.stderr)

    if args.question:
        run(args.question)
        return 0

    print("Reasoning agent - type a question (Ctrl-D or 'exit' to quit).", file=sys.stderr)
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(file=sys.stderr)
            return 0
        if question.lower() in {"exit", "quit"}:
            return 0
        if question:
            run(question)


if __name__ == "__main__":
    sys.exit(main())
