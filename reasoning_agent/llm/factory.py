from __future__ import annotations

from ..config import MODEL_EXTRAS, PROVIDERS, Settings
from .base import LLMClient, LLMError
from .mock import MockLLM
from .openai_compatible import OpenAICompatibleClient


def build_client(settings: Settings) -> LLMClient:
    """Create the LLM client named by ``settings.provider``."""
    if settings.provider == "mock":
        return MockLLM()
    if settings.provider not in PROVIDERS and not settings.base_url:
        raise LLMError(f"Unknown LLM_PROVIDER {settings.provider!r}; set LLM_BASE_URL for a custom endpoint")
    key = settings.api_key
    if not key:
        env = PROVIDERS.get(settings.provider, {}).get("key_env", "LLM_API_KEY")
        raise LLMError(f"No API key found. Set {env} (see .env.example).")
    return OpenAICompatibleClient(
        base_url=settings.base_url,
        api_key=key,
        default_model=settings.model,
        name=settings.provider,
        extra_body=MODEL_EXTRAS,
    )
