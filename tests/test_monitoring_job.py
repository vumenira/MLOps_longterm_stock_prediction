import json
from datetime import UTC, datetime, timedelta

import mlflow
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("evidently")

from prometheus_client import generate_latest

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.monitoring import job

NAME = "excess_return_quantiles"
NOW = datetime(2026, 12, 7, 12, 10, tzinfo=UTC)


@pytest.fixture
def cluster(tmp_path, monkeypatch, log_tiny_baseline):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    version = log_tiny_baseline(NAME, {"git_commit": "abc", "data_version": "x"})
    client = mlflow.MlflowClient()
    client.set_model_version_tag(NAME, version, "uc_version", "9")
    client.set_registered_model_alias(NAME, "champion", version)

    rng = np.random.default_rng(0)
    data = tmp_path / "monitoring"
    data.mkdir()
    reference = pd.DataFrame({f: rng.normal(size=500) for f in FEATURES})
    reference["sector"] = "Tech"
    reference.assign(ticker="AAA", as_of=pd.Timestamp("2015-01-02")).to_parquet(
        data / "reference.parquet"
    )
    pd.DataFrame(
        {
            "ticker": ["AAA"],
            "as_of": [pd.Timestamp("2024-01-02")],
            "label": [0.05],
            "label_end": [pd.Timestamp("2024-07-01")],
        }
    ).to_parquet(data / "labels.parquet")

    logs = tmp_path / "requests"
    logs.mkdir()
    for key, value in {
        "MLFLOW_TRACKING_URI": uri,
        "REQUEST_LOG_DIR": str(logs),
        "MONITORING_DIR": str(data),
        "MIN_ROWS": "100",
    }.items():
        monkeypatch.setenv(key, value)
    yield logs, data, version
    mlflow.set_tracking_uri(None)
    mlflow.set_registry_uri(None)


def write_requests(logs, rows):
    rng = np.random.default_rng(1)
    with (logs / f"{NOW:%Y-%m-%d}.jsonl").open("w") as handle:
        for i in range(rows):
            record = {f: float(rng.normal()) for f in FEATURES} | {"sector": "Tech"}
            record |= {f"q{q}": q - 0.5 for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
            record |= {
                "time": (NOW - timedelta(minutes=5)).isoformat(),
                "request_id": "r1",
                "ticker": "AAA",
                "as_of": "2024-01-02" if i == 0 else "2025-01-02",
            }
            handle.write(json.dumps(record) + "\n")


def test_job_pushes_metrics_and_logs_a_run_with_the_report(cluster):
    logs, data, _ = cluster
    write_requests(logs, 150)
    pushed = []

    metrics = job.run(NOW, lambda gateway, job, registry: pushed.append(registry))

    assert metrics["window_rows"] == 150 and metrics["labeled_rows"] == 1
    assert "feature_score.ret_12m" in metrics
    assert (data / "reference_predictions_uc9.parquet").exists()
    text = generate_latest(pushed[0]).decode()
    assert 'drift_feature_score{feature="ret_12m"}' in text
    assert "drift_model_uc_version 9.0" in text
    (run,) = mlflow.search_runs(
        experiment_names=["drift_monitoring"], output_format="list"
    )
    assert run.data.params["window_end"] == NOW.isoformat()
    assert run.data.params["uc_version"] == "9"
    artifacts = {
        a.path for a in mlflow.MlflowClient().list_artifacts(run.info.run_id, "reports")
    }
    assert artifacts == {"reports/data_drift.html", "reports/prediction_drift.html"}


def test_small_window_pushes_counts_without_loading_the_model(cluster):
    logs, data, _ = cluster
    write_requests(logs, 10)
    pushed = []

    metrics = job.run(NOW, lambda gateway, job, registry: pushed.append(registry))

    assert metrics == {"window_rows": 10.0, "labeled_rows": 1.0}
    assert not (data / "reference_predictions_uc9.parquet").exists()
    assert "drift_feature_score" not in generate_latest(pushed[0]).decode()


def test_metrics_are_pushed_even_when_mlflow_fails(cluster, monkeypatch):
    logs, _, _ = cluster
    write_requests(logs, 10)
    pushed = []

    def broken(name):
        raise ConnectionError("mlflow down")

    monkeypatch.setattr(job, "experiment_id", broken)
    with pytest.raises(ConnectionError):
        job.run(NOW, lambda gateway, job, registry: pushed.append(registry))

    assert "drift_window_rows 10.0" in generate_latest(pushed[0]).decode()
