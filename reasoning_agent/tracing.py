"""Writes full per-question traces (plans, raw model output, hidden reasoning)
to ``logs/traces/``. These are for debugging only and never shown to the user."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .orchestrator import SolveResult


def write_trace(result: SolveResult, log_dir: Path) -> Path:
    traces = Path(log_dir) / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")[:-3]
    slug = re.sub(r"[^a-z0-9]+", "-", result.question.lower())[:40].strip("-") or "question"
    path = traces / f"{stamp}_{slug}.json"
    path.write_text(json.dumps(result.trace(), indent=2, default=str), encoding="utf-8")
    return path
