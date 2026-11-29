"""Provider-agnostic LLM interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


class LLMError(RuntimeError):
    """The provider failed (network, auth, rate limit after retries, ...).

    ``str(err)`` keeps the full provider message for logs; ``public_message``
    is a short, safe description that may be shown to users.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def public_message(self) -> str:
        if self.status == 429:
            return "the LLM provider's rate limit was reached; please try again shortly"
        if self.status in (401, 403):
            return "the LLM provider rejected the API key"
        if self.status and self.status >= 500:
            return f"the LLM provider is unavailable (HTTP {self.status})"
        if self.status:
            return f"the LLM provider returned an error (HTTP {self.status})"
        return "the LLM provider could not be reached"


@dataclass
class LLMResponse:
    content: str
    model: str
    reasoning: str | None = None  # provider-side hidden reasoning, logged only
    usage: dict = field(default_factory=dict)


class LLMClient(ABC):
    """Minimal interface the agent depends on. Swap providers by implementing it."""

    name: str = "base"

    @abstractmethod
    def complete(
        self,
        system: str,
        user: str,
        *,
        role: str,
        model: str | None = None,
        temperature: float = 0.0,
        json_mode: bool = True,
    ) -> LLMResponse:
        """Return the model's reply.

        ``role`` names the agent phase ("planner", "executor", "resolver",
        "critic"). Real clients use it only for logging; the mock client uses it
        to pick a scripted reply.
        """
