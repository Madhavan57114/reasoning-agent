import httpx

from reasoning_agent.llm.base import LLMError
from reasoning_agent.llm.openai_compatible import _retry_delay


def _resp(text="", headers=None):
    return httpx.Response(429, text=text, headers=headers or {})


def test_retry_delay_uses_provider_hint_in_body():
    r = _resp('{"error":{"message":"Rate limit reached ... Please try again in 8.5725s."}}')
    assert 8.5 < _retry_delay(r, 1) < 9.5


def test_retry_delay_minutes_and_header():
    assert 72 < _retry_delay(_resp("try again in 1m12.5s"), 1) < 74
    assert _retry_delay(_resp(headers={"retry-after": "3"}), 1) == 3.5


def test_retry_delay_falls_back_to_exponential():
    assert _retry_delay(_resp(), 1) == 2
    assert _retry_delay(_resp(), 3) == 8


def test_public_message_hides_provider_details():
    err = LLMError("HTTP 429: ... organization `org_secret` ...", status=429)
    assert "org_secret" not in err.public_message
    assert "rate limit" in err.public_message


def test_client_fails_fast_when_provider_asks_for_long_wait():
    import pytest
    from reasoning_agent.llm.openai_compatible import OpenAICompatibleClient

    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, text='{"error":{"message":"tokens per day (TPD) ... Please try again in 6m23.6s."}}')

    client = OpenAICompatibleClient("https://example.invalid/v1", "k", "m", max_wait=65)
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as exc:
        client.complete("s", "u", role="planner")
    assert exc.value.status == 429
    assert len(calls) == 1  # no 12-minute retry loop


def test_client_returns_content_and_hidden_reasoning():
    from reasoning_agent.llm.openai_compatible import OpenAICompatibleClient

    def handler(request):
        return httpx.Response(200, json={"model": "m", "usage": {"total_tokens": 5},
                                         "choices": [{"message": {"content": "{}", "reasoning": "secret"}}]})

    client = OpenAICompatibleClient("https://example.invalid/v1", "k", "m")
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    resp = client.complete("s", "u", role="planner")
    assert resp.content == "{}" and resp.reasoning == "secret" and resp.usage == {"total_tokens": 5}
