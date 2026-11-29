from fastapi.testclient import TestClient

from reasoning_agent.api import app, get_agent

from .conftest import APPLES_Q, approve, execution, plan, resolved


def test_solve_endpoint(make_agent):
    agent, _ = make_agent({
        "planner": [plan()], "executor": [execution()], "resolver": [resolved()], "critic": [approve()],
    })
    app.dependency_overrides[get_agent] = lambda: agent
    try:
        client = TestClient(app)
        r = client.post("/solve", json={"question": APPLES_Q})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "success" and body["answer"] == "9 apples"
        assert set(body) == {"answer", "status", "reasoning_visible_to_user", "metadata"}
        assert client.post("/solve", json={"question": ""}).status_code == 422
        assert client.get("/health").json() == {"status": "ok"}
    finally:
        app.dependency_overrides.clear()
