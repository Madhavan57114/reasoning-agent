"""HTTP interface.

    uvicorn reasoning_agent.api:app --port 8000
    curl -s localhost:8000/solve -H 'content-type: application/json' \
         -d '{"question": "If a train leaves at 14:30 and arrives at 18:05, how long is the journey?"}'
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from .orchestrator import ReasoningAgent
from .schemas import AgentResponse
from .tracing import write_trace

app = FastAPI(title="Multi-step reasoning agent", version="1.0.0")


class SolveRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@lru_cache(maxsize=1)
def get_agent() -> ReasoningAgent:
    return ReasoningAgent()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/solve", response_model=AgentResponse)
def solve(req: SolveRequest, agent: ReasoningAgent = Depends(get_agent)) -> AgentResponse:
    if not req.question.strip():
        raise HTTPException(status_code=422, detail="question must not be blank")
    result = agent.solve_with_trace(req.question)
    try:
        write_trace(result, agent.settings.log_dir)
    except OSError:
        pass
    return result.response
