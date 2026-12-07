import threading

from fastapi.testclient import TestClient

from mlops_longterm_stock_prediction.serving.common import LoadError, create_service


def blocking_loader(release: threading.Event):
    def load():
        if not release.wait(5):
            raise TimeoutError("not released")
        return {"model_version": "1"}, {}

    return load


def test_ready_is_503_until_the_loader_succeeds_and_live_is_always_200():
    release = threading.Event()
    app = create_service("test", blocking_loader(release))
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        not_ready = client.get("/health/ready")
        assert not_ready.status_code == 503
        assert not_ready.json()["status"] == "not ready"

        release.set()
        assert app.state.readiness.wait(5)
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["model_version"] == "1"
        assert client.get("/health/live").status_code == 200


def test_loader_retries_and_reports_the_failure_details():
    calls = []

    def load():
        calls.append(1)
        if len(calls) < 3:
            raise LoadError("no model yet", alias="champion")
        return {"model_version": "2"}, {}

    app = create_service("test", load, retry_seconds=0.01)
    with TestClient(app) as client:
        assert app.state.readiness.wait(5)
        assert client.get("/health/ready").json()["attempts"] == 3
    assert len(calls) == 3


def test_failure_details_are_in_the_ready_body():
    def load():
        raise LoadError("stale", expected="aaa", found="bbb")

    app = create_service("test", load, retry_seconds=60)
    with TestClient(app) as client:
        app.state.readiness.wait(0.2)
        body = client.get("/health/ready").json()
    assert body["reason"] == "LoadError: stale"
    assert (body["expected"], body["found"]) == ("aaa", "bbb")


def test_metrics_count_requests_by_path_and_status(monkeypatch):
    monkeypatch.setenv("GIT_COMMIT", "abc123")
    app = create_service("test", lambda: ({}, {}))
    with TestClient(app) as client:
        for _ in range(3):
            client.get("/health/live")
        client.get("/nope")
        text = client.get("/metrics").text
    assert 'http_requests_total{path="/health/live",status="200"} 3.0' in text
    assert 'http_requests_total{path="other",status="404"} 1.0' in text
    assert 'git_commit="abc123"' in text
    assert "http_request_duration_seconds_bucket" in text


def test_foreign_details_attribute_does_not_break_the_ready_body():
    class SdkError(RuntimeError):
        def __init__(self, message):
            super().__init__(message)
            self.details = [object()]

    def load():
        raise SdkError("Schema 'stocks.nowhere' does not exist.")

    app = create_service("test", load, retry_seconds=60)
    with TestClient(app) as client:
        app.state.readiness.wait(0.2)
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert "stocks.nowhere" in response.json()["reason"]
