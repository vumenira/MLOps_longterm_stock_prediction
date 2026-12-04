from types import SimpleNamespace

import openai
import pytest

from mlops_longterm_stock_prediction.rag.llm import chat

LLM = {"temperature": 0.0, "max_tokens": 64, "max_retries": 2}


def completion(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        model="provider-model-2026",
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
    )


class FakeRateLimit(openai.RateLimitError):
    def __init__(self):
        Exception.__init__(self, "429 slow down")


def rate_limited() -> openai.RateLimitError:
    return FakeRateLimit()


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_chat_returns_text_tokens_model_id_and_latency():
    client = FakeClient([completion("An answer.")])
    response = chat(client, "Q?", "answer-model", LLM)
    assert response.text == "An answer."
    assert (response.prompt_tokens, response.completion_tokens) == (11, 7)
    assert response.model == "answer-model"
    assert response.model_id == "provider-model-2026"
    assert response.latency_s >= 0
    assert client.calls[0]["temperature"] == 0.0
    assert client.calls[0]["max_tokens"] == 64


def test_chat_retries_with_backoff():
    waits = []
    client = FakeClient([rate_limited(), rate_limited(), completion("ok")])
    response = chat(client, "Q?", "m", LLM, sleep=waits.append)
    assert response.text == "ok"
    assert response.attempts == 3
    assert waits == [2, 4]


def test_chat_gives_up_after_max_retries():
    client = FakeClient([rate_limited()] * 3)
    with pytest.raises(openai.RateLimitError):
        chat(client, "Q?", "m", LLM, sleep=lambda s: None)
    assert len(client.calls) == 3
