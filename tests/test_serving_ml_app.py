import json

import mlflow
import pytest
from fastapi.testclient import TestClient

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.serving.ml_app import create_app

NAME = "excess_return_quantiles"
LINEAGE = {
    "git_commit": "abc123",
    "data_version": "gold.features@v10",
    "benchmark": "SPY",
}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    yield uri
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)


def row(**overrides):
    features = {name: 0.1 for name in FEATURES} | {"sector": "Health Care"}
    return {"ticker": "JNJ", "as_of": "2026-04-17", "features": features | overrides}


def test_predict_returns_ordered_quantiles_and_the_model_version(
    registry, log_tiny_baseline
):
    version = log_tiny_baseline(NAME, LINEAGE)
    mlflow.MlflowClient().set_model_version_tag(NAME, version, "uc_version", "9")
    mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version)

    app = create_app(NAME, "champion")
    with TestClient(app) as client:
        assert app.state.readiness.wait(60), app.state.readiness.reason
        ready = client.get("/health/ready").json()
        response = client.post("/predict", json={"rows": [row(), row(ret_12m=None)]})
        metrics = client.get("/metrics").text

    assert ready["model"]["version"] == version
    assert response.status_code == 200
    body = response.json()
    assert (body["model"]["uc_version"], body["model"]["git_commit"]) == ("9", "abc123")
    for prediction in body["predictions"]:
        quantiles = [prediction[f"q{q}"] for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        assert quantiles == sorted(quantiles)
    assert 'http_requests_total{path="/predict",status="200"} 1.0' in metrics
    assert f'version="{version}"' in metrics and 'uc_version="9"' in metrics


def test_missing_feature_is_422_naming_it_and_counted(registry, log_tiny_baseline):
    version = log_tiny_baseline(NAME, LINEAGE)
    mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version)
    incomplete = row()
    del incomplete["features"]["vol_60d"]

    app = create_app(NAME, "champion")
    with TestClient(app) as client:
        assert app.state.readiness.wait(60), app.state.readiness.reason
        response = client.post("/predict", json={"rows": [incomplete]})
        metrics = client.get("/metrics").text

    assert response.status_code == 422
    assert "vol_60d" in response.text
    assert 'prediction_errors_total{reason="validation"} 1.0' in metrics


def test_not_ready_while_the_alias_does_not_exist(registry, log_tiny_baseline):
    log_tiny_baseline(NAME, LINEAGE)

    app = create_app(NAME, "missing", retry_seconds=60)
    with TestClient(app) as client:
        app.state.readiness.wait(5)
        ready = client.get("/health/ready")
        predict = client.post("/predict", json={"rows": [row()]})

    assert ready.status_code == 503
    assert "missing" in ready.json()["reason"]
    assert predict.status_code == 503


def test_every_served_row_is_logged_with_one_request_id(
    registry, log_tiny_baseline, tmp_path
):
    version = log_tiny_baseline(NAME, LINEAGE)
    mlflow.MlflowClient().set_model_version_tag(NAME, version, "uc_version", "9")
    mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version)
    log_dir = tmp_path / "requests"

    app = create_app(NAME, "champion", request_log_dir=str(log_dir))
    with TestClient(app) as client:
        assert app.state.readiness.wait(60), app.state.readiness.reason
        response = client.post("/predict", json={"rows": [row()] * 20})
        metrics = client.get("/metrics").text

    assert response.status_code == 200
    (log_file,) = log_dir.glob("*.jsonl")
    records = [json.loads(line) for line in log_file.read_text().splitlines()]
    assert len(records) == 20
    assert len({r["request_id"] for r in records}) == 1
    first = records[0]
    assert (first["ticker"], first["as_of"], first["sector"]) == (
        "JNJ",
        "2026-04-17",
        "Health Care",
    )
    assert set(FEATURES) | {"q0.1", "q0.5", "q0.9", "time"} <= first.keys()
    assert (first["model_version"], first["uc_version"]) == (version, "9")
    assert "request_log_rows_written_total 20.0" in metrics
    assert "ml_predict_rows_total 20.0" in metrics


def test_unwritable_log_still_returns_predictions_and_counts_errors(
    registry, log_tiny_baseline, tmp_path
):
    version = log_tiny_baseline(NAME, LINEAGE)
    mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version)
    blocked = tmp_path / "not-a-directory"
    blocked.write_text("")

    app = create_app(NAME, "champion", request_log_dir=str(blocked))
    with TestClient(app) as client:
        assert app.state.readiness.wait(60), app.state.readiness.reason
        response = client.post("/predict", json={"rows": [row(), row()]})
        metrics = client.get("/metrics").text

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2
    assert "request_log_errors_total 2.0" in metrics
    assert "request_log_rows_written_total 0.0" in metrics


def test_any_log_failure_still_returns_predictions(
    registry, log_tiny_baseline, tmp_path, monkeypatch
):
    from mlops_longterm_stock_prediction.serving import ml_app

    version = log_tiny_baseline(NAME, LINEAGE)
    mlflow.MlflowClient().set_registered_model_alias(NAME, "champion", version)

    def broken(self, rows, predictions, model):
        raise TypeError("not serializable")

    monkeypatch.setattr(ml_app.RequestLog, "_write", broken)
    app = create_app(NAME, "champion", request_log_dir=str(tmp_path))
    with TestClient(app) as client:
        assert app.state.readiness.wait(60), app.state.readiness.reason
        response = client.post("/predict", json={"rows": [row()]})
        metrics = client.get("/metrics").text

    assert response.status_code == 200
    assert "request_log_errors_total 1.0" in metrics
