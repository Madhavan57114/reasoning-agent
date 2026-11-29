"""Scripted LLM used by the unit tests (no network, no API key).

Replies are queued per agent role, so a test can describe a full scenario,
e.g. "the executor gets the arithmetic wrong on the first attempt and right on
the second", and assert how the orchestrator reacts.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from typing import Any

from .base import LLMClient, LLMError, LLMResponse


class MockLLM(LLMClient):
    name = "mock"

    def __init__(self, script: dict[str, list[Any]] | None = None) -> None:
        self.queues: dict[str, deque] = defaultdict(deque)
        self.calls: list[dict] = []
        for role, replies in (script or {}).items():
            self.add(role, *replies)

    def add(self, role: str, *replies: Any) -> "MockLLM":
        """Queue replies for a role. A dict/list is JSON-encoded; a str is sent
        verbatim (useful for testing malformed output); an Exception is raised."""
        for reply in replies:
            self.queues[role].append(reply)
        return self

    def complete(self, system, user, *, role, model=None, temperature=0.0, json_mode=True):
        self.calls.append({"role": role, "system": system, "user": user, "temperature": temperature})
        if not self.queues[role]:
            raise LLMError(f"MockLLM: no scripted reply left for role {role!r}")
        reply = self.queues[role].popleft()
        if isinstance(reply, Exception):
            raise reply
        content = reply if isinstance(reply, str) else json.dumps(reply)
        return LLMResponse(content=content, model=model or "mock", reasoning=f"(mock reasoning for {role})")

    def calls_for(self, role: str) -> list[dict]:
        return [c for c in self.calls if c["role"] == role]
