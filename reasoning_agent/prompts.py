"""Loads prompt templates from ``prompts/*.yaml``.

Templates use ``$placeholders`` (string.Template) rather than ``{braces}`` so
the JSON examples inside the prompts need no escaping. Literal dollar amounts
such as "$1.10" are left untouched by ``safe_substitute``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

import yaml

from .config import PROMPTS_DIR
from .tools import TOOL_DOCS


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    system: str
    user: str

    def render(self, **values: object) -> tuple[str, str]:
        values.setdefault("tools", "TOOLS (calculator)\n" + TOOL_DOCS)
        values.setdefault("feedback", "")
        values = {k: "" if v is None else str(v) for k, v in values.items()}
        return (
            Template(self.system).safe_substitute(values),
            Template(self.user).safe_substitute(values),
        )


@lru_cache(maxsize=None)
def load_prompt(name: str, directory: Path | None = None) -> PromptTemplate:
    path = Path(directory or PROMPTS_DIR) / f"{name}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PromptTemplate(name=data.get("name", name), system=data["system"], user=data["user"])
