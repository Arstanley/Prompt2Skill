from types import SimpleNamespace

import openai
import pytest

from prompt2skill.agents.tools import _llm


@pytest.mark.parametrize("error", [
    "Unsupported parameter: 'temperature'",
    "gpt-5.5 doesn't support temperature=0.2 while reasoning is active",
    None,
])
def test_llm_temperature_compatibility(monkeypatch, error):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if error and len(calls) == 1:
            raise ValueError(error)
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content="answer"))])

    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: client)
    monkeypatch.setenv("P2S_AGENT_MODEL", "gpt-5.5")
    monkeypatch.setenv("P2S_AGENT_BASE_URL", "https://proxy.invalid/v1")
    monkeypatch.setenv("P2S_AGENT_API_KEY", "test")

    assert _llm([{"role": "user", "content": "test"}]) == "answer"
    assert calls[0]["temperature"] == 0.2
    assert len(calls) == (2 if error else 1)
    if error:
        assert "temperature" not in calls[1]
        assert calls[1]["max_tokens"] == calls[0]["max_tokens"]
        assert calls[1]["model"] == calls[0]["model"]
        assert calls[1]["messages"] == calls[0]["messages"]
