"""Call an LLM and get back a validated Pydantic object.

Handles the usual ways models break JSON: code fences, leading prose, <think>
blocks, and outright schema violations. On a parse/validation failure the model
is asked once more with the exact error ("repair" call).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from .llm.base import LLMClient, LLMError

T = TypeVar("T", bound=BaseModel)

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


class StructuredOutputError(LLMError):
    pass


@dataclass
class CallRecord:
    """Everything about one LLM call - written to the trace log, never to the user."""

    role: str
    model: str
    system: str
    user: str
    raw_output: str
    hidden_reasoning: str | None
    repaired: bool
    usage: dict

    def to_dict(self, include_prompts: bool = False) -> dict:
        d = {
            "role": self.role,
            "model": self.model,
            "raw_output": self.raw_output,
            "hidden_reasoning": self.hidden_reasoning,
            "repaired": self.repaired,
            "usage": self.usage,
        }
        if include_prompts:
            d.update(system=self.system, user=self.user)
        return d


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply."""
    text = _THINK.sub("", text or "").strip()
    text = _FENCE.sub("", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise json.JSONDecodeError("top-level JSON value is not an object", text, 0)
    return obj


def call_structured(
    llm: LLMClient,
    schema: type[T],
    system: str,
    user: str,
    *,
    role: str,
    model: str | None = None,
    temperature: float = 0.0,
) -> tuple[T, CallRecord]:
    repaired = False
    prompt_user = user
    last_error = ""
    for attempt in range(2):
        try:
            resp = llm.complete(system, prompt_user, role=role, model=model, temperature=temperature)
        except LLMError as exc:
            # Groq returns HTTP 400 "json_validate_failed" when JSON mode output is
            # invalid; treat it like a parse failure and try the repair prompt once.
            if attempt == 0 and "json" in str(exc).lower() and "400" in str(exc):
                last_error = str(exc)[:300]
                prompt_user = _repair_prompt(user, "(invalid JSON)", last_error)
                repaired = True
                continue
            raise
        record = CallRecord(role, resp.model, system, prompt_user, resp.content, resp.reasoning, repaired, resp.usage)
        try:
            return schema.model_validate(extract_json(resp.content)), record
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = str(exc)[:600]
            prompt_user = _repair_prompt(user, resp.content, last_error)
            repaired = True
    raise StructuredOutputError(f"{role}: model output did not match {schema.__name__}: {last_error}")


def _repair_prompt(original_user: str, bad_output: str, error: str) -> str:
    return (
        f"{original_user}\n\n"
        "Your previous reply could not be used.\n"
        f"Previous reply:\n{bad_output[:1500]}\n\n"
        f"Error:\n{error}\n\n"
        "Reply again with ONLY one valid JSON object that has exactly the required keys."
    )
