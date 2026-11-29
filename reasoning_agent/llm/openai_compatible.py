"""Client for any OpenAI-compatible Chat Completions API.

Groq, OpenAI, Together, Fireworks, Ollama, vLLM and Google Gemini (via its
OpenAI-compatible endpoint) all speak this protocol, so one small client
covers them. Uses plain ``httpx`` to keep dependencies minimal.
"""

from __future__ import annotations

import logging
import re
import time

import httpx

from .base import LLMClient, LLMError, LLMResponse

log = logging.getLogger(__name__)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class OpenAICompatibleClient(LLMClient):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        default_model: str,
        *,
        name: str = "openai-compatible",
        timeout: float = 60.0,
        max_attempts: int = 8,
        max_wait: float = 65.0,
        extra_body: dict | None = None,
    ) -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.max_attempts = max_attempts
        self.max_wait = max_wait
        self.extra_body = extra_body or {}
        self._http = httpx.Client(
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )

    def complete(self, system, user, *, role, model=None, temperature=0.0, json_mode=True):
        model = model or self.default_model
        body = {
            "model": model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **self.extra_body.get(model, {}),
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        last_error = "unknown error"
        last_status: int | None = None
        for attempt in range(1, self.max_attempts + 1):
            try:
                resp = self._http.post(f"{self.base_url}/chat/completions", json=body)
            except httpx.HTTPError as exc:
                last_error, last_status = f"network error: {exc}", None
            else:
                last_status = resp.status_code
                if resp.status_code == 200:
                    data = resp.json()
                    msg = data["choices"][0]["message"]
                    return LLMResponse(
                        content=msg.get("content") or "",
                        model=data.get("model", model),
                        reasoning=msg.get("reasoning"),
                        usage=data.get("usage") or {},
                    )
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code not in RETRYABLE_STATUS:
                    # JSON-mode validation failures come back as 400 with the
                    # model's raw text; surface them so the caller can repair.
                    raise LLMError(last_error, status=resp.status_code)
                wait = _retry_delay(resp, attempt)
                if wait > self.max_wait:
                    # e.g. a daily token quota: waiting minutes inside a request
                    # is worse than failing fast with a clear message.
                    raise LLMError(
                        f"{last_error} (provider asks to wait {wait:.0f}s; limit is {self.max_wait:.0f}s)",
                        status=resp.status_code,
                    )
                log.warning("[%s/%s] HTTP %s - retrying in %.1fs", role, model, resp.status_code, wait)
                time.sleep(wait)
                continue
            time.sleep(min(2 ** attempt, 30))
        raise LLMError(f"{self.name} failed after {self.max_attempts} attempts: {last_error}", status=last_status)


_TRY_AGAIN = re.compile(r"try again in\s+(?:(\d+)m)?([\d.]+)s", re.IGNORECASE)


def _retry_delay(resp: httpx.Response, attempt: int) -> float:
    """Honour Retry-After or the provider's "try again in 8.57s" hint, else back off exponentially."""
    retry_after = resp.headers.get("retry-after", "")
    hinted = None
    if retry_after.replace(".", "", 1).isdigit():
        hinted = float(retry_after)
    match = _TRY_AGAIN.search(resp.text or "")
    if match:
        body_hint = int(match.group(1) or 0) * 60 + float(match.group(2))
        hinted = max(hinted or 0, body_hint)
    if hinted is not None:
        return hinted + 0.5
    return float(min(2 ** attempt, 30))
