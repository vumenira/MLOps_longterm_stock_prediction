from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops_longterm_stock_prediction.rag import qa
from mlops_longterm_stock_prediction.rag.config import index_sha, load_rag_config
from mlops_longterm_stock_prediction.rag.prompts import REFUSAL
from mlops_longterm_stock_prediction.serving.llm_app import create_app

CONFIG = load_rag_config()


class StubClient:
    def __init__(self, text: str):
        self.text = text
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            model="provider-model-2026",
            choices=[SimpleNamespace(message=SimpleNamespace(content=self.text))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30),
        )


def snapshot(sha: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "chunk_id": ["JNJ-2025-1A-001", "JNJ-2025-7-002", "KO-2025-1A-001"],
            "ticker": ["JNJ", "JNJ", "KO"],
            "section": ["1A", "7", "1A"],
            "text": ["talc litigation", "sales grew", "sugar taxes"],
            "embedding": [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]],
            "index_sha": sha,
        }
    )


@pytest.fixture(autouse=True)
def fake_embedding(monkeypatch):
    def embed(texts, model_name):
        return np.tile(np.array([[0.8, 0.6]], dtype=np.float32), (len(texts), 1))

    monkeypatch.setattr(qa, "embed", embed)


def start(text: str, sha: str = index_sha(CONFIG)):
    client = StubClient(text)
    app = create_app(
        CONFIG, lambda: snapshot(sha), lambda base_url: client, retry_seconds=60
    )
    return app, client


def test_ask_returns_answer_citations_and_tokens():
    app, stub = start("Talc suits are pending [JNJ-2025-1A-001].")
    with TestClient(app) as client:
        assert app.state.readiness.wait(5), app.state.readiness.reason
        ready = client.get("/health/ready").json()
        body = client.post(
            "/ask", json={"ticker": "JNJ", "question": "Lawsuits?"}
        ).json()
        metrics = client.get("/metrics").text

    assert ready["config_sha"] and ready["index_sha"] == index_sha(CONFIG)
    assert set(ready["prompt_sha"]) == {"answer_rag"}
    assert body["cited"] == ["JNJ-2025-1A-001"] and body["cited_unknown"] == []
    assert body["chunk_ids"] == ["JNJ-2025-1A-001", "JNJ-2025-7-002"]
    assert (body["prompt_tokens"], body["completion_tokens"]) == (120, 30)
    assert body["model_id"] == "provider-model-2026" and not body["refusal"]
    assert 'llm_tokens_total{direction="in"} 120.0' in metrics
    assert len(stub.calls) == 1


def test_stale_index_is_503_with_both_hashes():
    app, _ = start("unused", sha="000000000000")
    with TestClient(app) as client:
        app.state.readiness.wait(0.5)
        response = client.get("/health/ready")

    assert response.status_code == 503
    body = response.json()
    assert body["index_sha_expected"] == index_sha(CONFIG)
    assert body["index_sha_found"] == ["000000000000"]


def test_unknown_ticker_is_422_without_an_llm_call():
    app, stub = start("unused")
    with TestClient(app) as client:
        assert app.state.readiness.wait(5)
        response = client.post("/ask", json={"ticker": "ZZZ", "question": "Risks?"})

    assert response.status_code == 422
    assert "ZZZ" in response.json()["detail"]
    assert stub.calls == []


def test_refusal_and_unknown_citation_are_counted():
    app, _ = start(REFUSAL)
    with TestClient(app) as client:
        assert app.state.readiness.wait(5)
        refused = client.post("/ask", json={"ticker": "KO", "question": "CEO pay?"})
        app.state.readiness.resources["client"].text = "See [KO-2025-7-009]."
        client.post("/ask", json={"ticker": "KO", "question": "Sales?"})
        metrics = client.get("/metrics").text

    assert refused.json()["refusal"] is True
    assert "answers_refused_total 1.0" in metrics
    assert "answers_unknown_citation_total 1.0" in metrics


def retrieve_snapshot(sha: str = index_sha(CONFIG)) -> pd.DataFrame:
    chunks = snapshot(sha)
    chunks["embedding"] = [[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]
    return chunks


def test_retrieve_returns_chunks_in_score_order_without_tokens():
    stub = StubClient("unused")
    app = create_app(CONFIG, retrieve_snapshot, lambda base_url: stub, retry_seconds=60)
    with TestClient(app) as client:
        assert app.state.readiness.wait(5)
        response = client.post(
            "/retrieve", json={"ticker": "JNJ", "query": "product liability"}
        )
        metrics = client.get("/metrics").text

    body = response.json()
    assert response.status_code == 200
    assert body["index_sha"] == index_sha(CONFIG)
    assert [c["chunk_id"] for c in body["chunks"]] == [
        "JNJ-2025-7-002",
        "JNJ-2025-1A-001",
    ]
    scores = [c["score"] for c in body["chunks"]]
    assert scores == sorted(scores, reverse=True)
    assert set(body["chunks"][0]) == {"chunk_id", "section", "score", "text"}
    assert stub.calls == []
    assert "llm_tokens_total{" not in metrics
    assert 'http_requests_total{path="/retrieve",status="200"} 1.0' in metrics


def test_retrieve_unknown_ticker_is_422_listing_the_index():
    app, _ = start("unused")
    with TestClient(app) as client:
        assert app.state.readiness.wait(5)
        response = client.post("/retrieve", json={"ticker": "XOM", "query": "Risks?"})

    assert response.status_code == 422
    assert "XOM" in response.json()["detail"]
    assert "JNJ, KO" in response.json()["detail"]


def test_retrieve_is_503_when_not_ready():
    app, _ = start("unused", sha="000000000000")
    with TestClient(app) as client:
        app.state.readiness.wait(0.5)
        response = client.post("/retrieve", json={"ticker": "JNJ", "query": "Risks?"})

    assert response.status_code == 503
    assert "not ready" in response.json()["detail"]
