import json
import logging
import os
import threading
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow.exceptions import MlflowException
from prometheus_client import Counter, Gauge
from pydantic import BaseModel, ConfigDict, create_model

from mlops_longterm_stock_prediction.features.build import FEATURES
from mlops_longterm_stock_prediction.serving.common import (
    RETRY_SECONDS,
    LoadError,
    create_service,
    not_ready_response,
)

log = logging.getLogger("serving")

DEFAULT_MODEL_NAME = "excess_return_quantiles"
DEFAULT_ALIAS = "champion"
LINEAGE_TAGS = ("git_commit", "data_version", "benchmark", "model_kind")

# Every feature is required in the request but may be null: the baseline falls
# back to its unconditional quantiles and LightGBM handles missing values.
Features = create_model(
    "Features",
    __config__=ConfigDict(extra="forbid"),
    **{
        name: (str | None if name == "sector" else float | None, ...)
        for name in FEATURES
    },
)


class Row(BaseModel):
    ticker: str
    as_of: date
    features: Features


class PredictRequest(BaseModel):
    rows: list[Row]


def to_frame(rows: list[Row]) -> pd.DataFrame:
    frame = pd.DataFrame([row.features.model_dump() for row in rows], columns=FEATURES)
    numeric = [name for name in FEATURES if name != "sector"]
    frame[numeric] = frame[numeric].astype("float64")
    return frame


def check_quantiles(predictions: pd.DataFrame) -> None:
    values = predictions.to_numpy(dtype=float)
    if np.isnan(values).any():
        raise ValueError("prediction contains NaN")
    if (np.diff(values, axis=1) < 0).any():
        raise ValueError("quantiles are not ordered")


class RequestLog:
    """Appends one JSON line per served row to <dir>/YYYY-MM-DD.jsonl: the current
    window of the drift job. A failed write is counted, never raised, so the
    analyst still gets the forecast."""

    def __init__(self, directory: str | None, written: Counter, errors: Counter):
        self.directory = Path(directory) if directory else None
        self.written, self.errors = written, errors
        self.lock = threading.Lock()

    def append(self, rows: list[Row], predictions: list[dict], model: dict) -> None:
        if self.directory is None:
            return
        try:
            self._write(rows, predictions, model)
        except Exception as error:  # noqa: BLE001 - the forecast is still returned
            self.errors.inc(len(rows))
            log.warning("request log write failed for %d rows: %s", len(rows), error)
            return
        self.written.inc(len(rows))

    def _write(self, rows: list[Row], predictions: list[dict], model: dict) -> None:
        now = datetime.now(UTC)
        request_id = uuid.uuid4().hex
        lines = "".join(
            json.dumps(
                {
                    "time": now.isoformat(),
                    "request_id": request_id,
                    "ticker": row.ticker,
                    "as_of": row.as_of.isoformat(),
                    **row.features.model_dump(),
                    **quantiles,
                    "model_version": model.get("version"),
                    "uc_version": model.get("uc_version"),
                }
            )
            + "\n"
            for row, quantiles in zip(rows, predictions, strict=True)
        )
        with self.lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / f"{now:%Y-%m-%d}.jsonl").open("a") as handle:
                handle.write(lines)


def load_model(name: str, alias: str) -> tuple[dict, dict]:
    client = mlflow.MlflowClient()
    try:
        version = client.get_model_version_by_alias(name, alias)
    except MlflowException as error:
        raise LoadError(
            f"no version of {name} has the alias {alias}: {error.message}",
            model_name=name,
            alias=alias,
        ) from error
    model = mlflow.pyfunc.load_model(f"models:/{name}@{alias}")
    example = model.input_example
    if example is None:
        raise LoadError(f"{name} v{version.version} has no input example")
    check_quantiles(model.predict(pd.DataFrame(example)[FEATURES]))

    tags = version.tags
    info = {
        "model": {
            "name": name,
            "alias": alias,
            "version": version.version,
            "uc_name": tags.get("uc_name"),
            "uc_version": tags.get("uc_version"),
            **{tag: tags.get(tag) for tag in LINEAGE_TAGS},
        }
    }
    return info, {"model": model}


def create_app(
    model_name: str | None = None,
    alias: str | None = None,
    retry_seconds: float = RETRY_SECONDS,
    request_log_dir: str | None = None,
):
    model_name = model_name or os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME)
    alias = alias or os.environ.get("SERVING_ALIAS", DEFAULT_ALIAS)
    request_log_dir = request_log_dir or os.environ.get("REQUEST_LOG_DIR")

    # The gauge is created after the app, but the loader thread only starts
    # with the app's lifespan, so it is defined by the time load() runs.
    def load():
        info, resources = load_model(model_name, alias)
        model = info["model"]
        served.labels(
            name=model["name"],
            alias=model["alias"],
            version=model["version"],
            uc_version=str(model["uc_version"]),
        ).set(1)
        return info, resources

    app = create_service("ml-service", load, retry_seconds)
    state, registry = app.state.readiness, app.state.metrics.registry
    errors = Counter(
        "prediction_errors_total",
        "Rejected or failed /predict requests",
        ["reason"],
        registry=registry,
    )
    served = Gauge(
        "served_model_info",
        "Model version this pod serves (1 = loaded)",
        ["name", "alias", "version", "uc_version"],
        registry=registry,
    )
    rows_served = Counter(
        "ml_predict_rows_total", "Rows returned by /predict", registry=registry
    )
    request_log = RequestLog(
        request_log_dir,
        Counter(
            "request_log_rows_written_total",
            "Rows appended to the request log",
            registry=registry,
        ),
        Counter(
            "request_log_errors_total",
            "Rows that could not be written to the request log",
            registry=registry,
        ),
    )

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError):
        if request.url.path == "/predict":
            errors.labels(reason="validation").inc()
        return JSONResponse({"detail": error.errors()}, status_code=422)

    @app.post("/predict")
    def predict(request: PredictRequest):
        if not state.ready:
            errors.labels(reason="not_ready").inc()
            return not_ready_response(state)
        try:
            predictions = state.resources["model"].predict(to_frame(request.rows))
            check_quantiles(predictions)
        except Exception as error:  # noqa: BLE001 - counted and returned as 500
            errors.labels(reason="model").inc()
            return JSONResponse(
                {"detail": f"prediction failed: {error}"}, status_code=500
            )
        records = predictions.to_dict("records")
        rows_served.inc(len(records))
        request_log.append(request.rows, records, state.info["model"])
        return {
            "model": state.info["model"],
            "predictions": [
                {"ticker": row.ticker, "as_of": row.as_of.isoformat(), **quantiles}
                for row, quantiles in zip(request.rows, records, strict=True)
            ],
        }

    return app
