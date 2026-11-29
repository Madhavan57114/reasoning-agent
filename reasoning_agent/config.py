"""Runtime configuration, read from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = Path(os.getenv("PROMPTS_DIR", PROJECT_ROOT / "prompts"))

# Provider presets: any OpenAI-compatible endpoint works.
PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
        # A different model family for the independent re-solve, so the two
        # solvers are less likely to share the same blind spot.
        "resolver_model": "qwen/qwen3.8-27b",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
        "resolver_model": "gpt-4o-mini",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-2.5-flash",
        "resolver_model": "gemini-2.5-flash",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "key_env": "OLLAMA_API_KEY",
        "model": "llama3.1",
        "resolver_model": "llama3.1",
    },
}

# Per-model request extras (e.g. reasoning effort for gpt-oss models).
MODEL_EXTRAS = {
    "openai/gpt-oss-120b": {"reasoning_effort": "medium"},
    "openai/gpt-oss-20b": {"reasoning_effort": "medium"},
}


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").lower())
    model: str | None = field(default_factory=lambda: os.getenv("LLM_MODEL"))
    resolver_model: str | None = field(default_factory=lambda: os.getenv("RESOLVER_MODEL"))
    base_url: str | None = field(default_factory=lambda: os.getenv("LLM_BASE_URL"))
    max_retries: int = field(default_factory=lambda: int(os.getenv("MAX_RETRIES", "2")))
    retry_temperature: float = field(default_factory=lambda: float(os.getenv("RETRY_TEMPERATURE", "0.4")))
    log_dir: Path = field(default_factory=lambda: Path(os.getenv("LOG_DIR", PROJECT_ROOT / "logs")))

    def __post_init__(self) -> None:
        preset = PROVIDERS.get(self.provider, {})
        self.model = self.model or preset.get("model")
        self.resolver_model = self.resolver_model or preset.get("resolver_model") or self.model
        self.base_url = self.base_url or preset.get("base_url")

    @property
    def api_key(self) -> str | None:
        env = PROVIDERS.get(self.provider, {}).get("key_env", "LLM_API_KEY")
        return os.getenv(env) or os.getenv("LLM_API_KEY")
