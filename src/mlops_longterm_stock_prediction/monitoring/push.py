from collections.abc import Callable
from datetime import datetime

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

JOB = "drift_monitor"

# Flat metric key prefix -> (Prometheus name, label name or None, help).
LABELED = {
    "feature_score": ("drift_feature_score", "feature", "Drift distance per feature"),
    "feature_detected": (
        "drift_feature_detected",
        "feature",
        "1 if Evidently flags the feature as drifted",
    ),
    "prediction_score": (
        "drift_prediction_score",
        "column",
        "Drift distance of the served median and 10-90 width",
    ),
    "coverage": ("drift_coverage", "quantile", "Share of labels below the quantile"),
}
PLAIN = {
    "share": ("drift_share", "Share of drifted features"),
    "window_rows": ("drift_window_rows", "Request-log rows in the window"),
    "labeled_rows": ("drift_labeled_rows", "Window rows with a matured label"),
    "pinball_mean": ("drift_pinball_mean", "Mean pinball loss on labeled rows"),
}


def build_registry(
    metrics: dict[str, float],
    window_end: datetime,
    finished: datetime,
    uc_version: int | None,
) -> CollectorRegistry:
    registry = CollectorRegistry()
    gauges: dict[str, Gauge] = {}
    for key, value in metrics.items():
        prefix, _, label = key.partition(".")
        if prefix in LABELED:
            name, label_name, doc = LABELED[prefix]
            if name not in gauges:
                gauges[name] = Gauge(name, doc, [label_name], registry=registry)
            gauges[name].labels(label).set(value)
        elif prefix in PLAIN:
            name, doc = PLAIN[prefix]
            Gauge(name, doc, registry=registry).set(value)
    Gauge(
        "drift_window_end_timestamp_seconds",
        "End of the window the job read",
        registry=registry,
    ).set(window_end.timestamp())
    Gauge(
        "drift_job_last_success_timestamp_seconds",
        "When the drift job last completed",
        registry=registry,
    ).set(finished.timestamp())
    if uc_version is not None:
        Gauge(
            "drift_model_uc_version",
            "Unity Catalog version of the monitored model",
            registry=registry,
        ).set(uc_version)
    return registry


def push(
    gateway: str,
    registry: CollectorRegistry,
    pusher: Callable = push_to_gateway,
) -> None:
    """PUT replaces the job's previous metrics, so a small window clears the old
    drift scores instead of repeating them."""
    pusher(gateway, job=JOB, registry=registry)
