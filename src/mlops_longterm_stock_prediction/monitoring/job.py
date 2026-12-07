"""Drift job: one run per CronJob tick. Reads the last window of the request log,
compares it with the reference, pushes the numbers to the Pushgateway and keeps
the report as a run in the in-cluster MLflow."""

import logging
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import mlflow
import pandas as pd
from prometheus_client import push_to_gateway

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.monitoring.drift import (
    MIN_ROWS,
    compute,
    window_bounds,
)
from mlops_longterm_stock_prediction.monitoring.push import build_registry, push
from mlops_longterm_stock_prediction.monitoring.windows import (
    attach_labels,
    read_window,
)

log = logging.getLogger("drift-monitor")


def reference_predictions(
    model_name: str, version, reference: pd.DataFrame, cache: Path
) -> pd.DataFrame:
    """What the served model predicts on its own training rows, computed once per
    model version (the cache lives on the monitoring volume). Keyed by the Unity
    Catalog version: in-cluster numbers restart when the registry is re-created."""
    uc_version = version.tags.get("uc_version") or f"local{version.version}"
    path = cache / f"reference_predictions_uc{uc_version}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    model = mlflow.pyfunc.load_model(f"models:/{model_name}/{version.version}")
    predictions = model.predict(reference[FEATURES]).reset_index(drop=True)
    predictions.to_parquet(path, index=False)
    log.info("cached reference predictions of UC v%s at %s", uc_version, path)
    return predictions


def experiment_id(name: str) -> str:
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name(name)
    return experiment.experiment_id if experiment else client.create_experiment(name)


def run(now: datetime | None = None, pusher=push_to_gateway) -> dict[str, float]:
    env = os.environ
    model_name = env.get("MODEL_NAME", "excess_return_quantiles")
    alias = env.get("SERVING_ALIAS", "champion")
    log_dir = Path(env.get("REQUEST_LOG_DIR", "/data/requests"))
    data_dir = Path(env.get("MONITORING_DIR", "/monitoring"))
    minutes = int(env.get("WINDOW_MINUTES", "10"))
    min_rows = int(env.get("MIN_ROWS", str(MIN_ROWS)))
    gateway = env.get("PUSHGATEWAY", "pushgateway:9091")

    now = now or datetime.now(UTC)
    start, end = window_bounds(now, minutes)
    window = read_window(log_dir, start, end)
    labeled = attach_labels(window, pd.read_parquet(data_dir / "labels.parquet"), now)

    version = mlflow.MlflowClient().get_model_version_by_alias(model_name, alias)
    uc_version = version.tags.get("uc_version")
    reference = pd.read_parquet(data_dir / "reference.parquet")
    if len(window) >= min_rows:
        predictions = reference_predictions(model_name, version, reference, data_dir)
    else:
        predictions = pd.DataFrame()
    result = compute(window, reference, predictions, labeled, min_rows)
    log.info("window %s..%s: %s", start, end, result.metrics)

    # Metrics first: an MLflow outage must not hide the drift numbers.
    registry = build_registry(
        result.metrics,
        window_end=end,
        finished=datetime.now(UTC),
        uc_version=int(uc_version) if uc_version else None,
    )
    push(gateway, registry, pusher)

    params = {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "window_minutes": minutes,
        "min_rows": min_rows,
        "model_name": model_name,
        "model_version": version.version,
        "uc_version": uc_version,
    }
    experiment = experiment_id(env.get("EXPERIMENT", "drift_monitoring"))
    with mlflow.start_run(
        experiment_id=experiment, run_name=f"window-{end:%Y%m%dT%H%M}"
    ):
        mlflow.log_params(params)
        mlflow.log_metrics(result.metrics)
        with tempfile.TemporaryDirectory() as tmp:
            for name, snapshot in result.snapshots.items():
                path = Path(tmp) / f"{name}.html"
                snapshot.save_html(str(path))
                mlflow.log_artifact(str(path), artifact_path="reports")
    return result.metrics


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run()


if __name__ == "__main__":
    main()
